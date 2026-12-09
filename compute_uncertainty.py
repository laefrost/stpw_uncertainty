"""Stage 2: token-level uncertainty measures for pre-generated answers.

Reads ``<exp_name>_<dataset>_generations.pkl`` (see README, "Generation files"),
rebuilds the top-``n`` alternatives of every generation step from the stored logits
and scores each step with

* the attribute-conditional von Neumann entropy (VNE) over the meaning and attribute
  encoders, for every configuration of the metric grid
  (``uncertainty.metric_specs``): ``H(M)``, ``H(C)``, ``H(M, C)`` and
  ``H(M | C) = H(M, C) - H(C)``;
* semantic entropy (SE) over NLI-derived meaning and attribute classes, in the same
  four-quantity form;
* the two token-level baselines, the entropy of the step's distribution and the
  negative log-probability of the emitted token;
* on request (``--baselines``), four published estimators adapted to the step level:
  Claim-Conditioned Probability, Semantic Density and Kernel Language Entropy over
  the NLI model (``--ellm_model_id``), and TokenSAR over a similarity model
  (``--token_sar_model``);
* on request (``--emb_baselines``), CCP / Semantic Density / KLE re-read from the
  kernels of the run's sentence encoders instead of the NLI model
  (``uncertainty.embedding_baselines``).

Every model behind a baseline is an option, so the baselines can be run with the
very models the VNE and SE configs read. ``--function_masking`` gives every estimator
the same function-word treatment: the VNE configs through their kernel masks, SE and
the baselines through the relation each of them reads (``uncertainty.function_masking``).

Writes ``<exp_name>_<dataset>_uqs.pkl`` (see README, "Output files").
"""
import torch
import logging
import random
from contextlib import nullcontext
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
from sklearn import metrics

import nltk

from models.embedders import (GEMMA_PROMPT_NAME, assert_finite_embeddings, encode_batched,
                              load_embedder)
from models.nli import NLI
from uncertainty.se import compute_se_across_subsequences, generate_semantic_subsequence_ids
from uncertainty.ccp import (calc_ccp, compute_ccp_relations, generated_function_mask,
                             is_stopword, nltk_stopword, reference_stopword)
from uncertainty.semantic_density import (calc_semantic_density,
                                          compute_semantic_density_relations,
                                          semantic_density_weights)
from uncertainty.kernel_language_entropy import calc_kle, compute_kle_relations
from uncertainty.token_sar import (TokenRelevanceModel, greedy_log_likelihoods,
                                   token_level_sar_scores, token_similarities)
from uncertainty import embedding_baselines as emb_baselines
from uncertainty.function_masking import (mask_ccp_relations, mask_kle_relations,
                                          mask_se_partitions, mask_semantic_density_relations,
                                          mask_token_similarities, mode_label,
                                          parse_function_masking_modes)
from uncertainty.vne import (FUNCTION_MODES, NAME_MASKS, TYPE_GATES,
                             compute_vne_across_subsequences)
from uncertainty.metric_specs import (  # noqa: F401 -- re-exported
    DEFAULT_GAMMAS, DEFAULT_TARGETED, OPTIONAL_SPEC_KEYS, SE_METRIC, SPEC_KEYS,
    build_metrics, attribute_kernel_gamma, default_metrics, function_embedding_blockers,
    metric_name, metric_stage_name, parse_gamma, parse_gammas, parse_targeted,
    targeted_modes, uniform_weights)
from utils.subsequences import generate_subsequences
from sklearn.metrics.pairwise import cosine_similarity
from utils.utils import ensure_nltk_data, get_parser, save, setup_logger, load
from utils.timing import StageTimer
# Token-type classification (the function-word reference set + the number /
# function-word / punctuation masks over a step's alternatives).
from utils.token_types import build_capitalized_ids, build_token_type_masks
# Which block of a two-view encoding is the attribute view and which the meaning view.
from utils.nested_views import embedding_layout, split_views
import numpy as np
import os

SEED = 6400
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)
setup_logger()


def scatter_encoded(flat, bounds, encode_masks, s_index):
    """One step's ``(n, d)`` embeddings, NaN where an alternative was not encoded.

    The encoder is handed only the alternatives the run needs (see
    ``function_embedding_blockers``); this puts the returned rows back where they
    belong so embeddings, probabilities and token-type masks stay index-aligned.
    The gaps are NaN rather than zeros so that anything reading a skipped row
    produces NaN instead of a plausible-looking vector at the origin.
    """
    block = flat[bounds[s_index]:bounds[s_index + 1]]
    keep = encode_masks[s_index]
    if keep.all():
        return block
    full = np.full((keep.shape[0], flat.shape[1]), np.nan, dtype=flat.dtype)
    full[keep] = block
    return full


#: The published estimators ``--baselines`` can add, in the order they are scored. The
#: first three read the NLI model, TokenSAR a similarity model.
BASELINES = ('ccp', 'semantic_density', 'kle', 'token_sar')
NLI_BASELINES = ('ccp', 'semantic_density', 'kle')
#: Where each NLI baseline's per-step relations live in the NLI cache.
RELATION_KEYS = {'ccp': 'ccp_relations', 'semantic_density': 'semantic_density_relations',
                 'kle': 'kle_relations'}
#: ``--ccp_stopwords`` -> the predicate on the generated token's string; ``None`` for 'vne',
#: which reads the step's function-word mask instead (uncertainty.ccp.generated_function_mask).
CCP_STOPWORD_FNS = {'vne': None, 'nltk': nltk_stopword, 'reference': reference_stopword,
                    'normalized': is_stopword}


def parse_baselines(values):
    """``--baselines`` -> the list of baselines to score (``[]`` for unset / ``'none'``).

    Accepts the names of :data:`BASELINES`, ``'all'``, ``'none'``, in one list or comma-joined.
    """
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    names = [v.strip().lower() for value in values for v in str(value).split(',') if v.strip()]
    if not names or 'none' in names:
        if len(names) > 1:
            raise ValueError(f"--baselines: 'none' cannot be combined with {names}")
        return []
    if 'all' in names:
        return list(BASELINES)
    unknown = [n for n in names if n not in BASELINES]
    if unknown:
        raise ValueError(f"--baselines: unknown baseline(s) {unknown}; expected "
                         f"{list(BASELINES)}, 'all' or 'none'")
    return [b for b in BASELINES if b in names]


def chosen_index(step):
    """Index of the actually-generated ("chosen") alternative within a step's alternatives.

    The chosen alternative is the one whose final token matches the last token of the
    step's ``current_seq``; 0 when the step carries no token-level fields.
    """
    current_seq = step.get('current_seq')
    alternatives = step.get('alternative_sequence_tokens')
    if not current_seq or not alternatives:
        return 0
    chosen_token = current_seq[-1]
    for k, alt in enumerate(alternatives):
        if alt and alt[-1] == chosen_token:
            return k
    return 0


def load_embedding_baseline_thresholds(gammas, emb_model, emb_model_id, attribute_model, attribute_gamma,
                                       test_data_path, grid_mode='scalar', attribute_override=None,
                                       meaning_override=None,
                                       offsets=emb_baselines.DEFAULT_STD_OFFSETS,
                                       criterion=emb_baselines.DEFAULT_CRITERION,
                                       batch_size=256, view_layout=None):
    """The cuts of the embedding CCP (``--emb_baselines ccp``): where "same meaning" begins
    under each meaning kernel and where "same attribute" begins under the attribute kernel.

    Each cut is the best-separating candidate on the pair file ``test_data_path`` (see
    ``embedding_baselines.calibrate_thresholds``). The pairs are encoded as the pipeline
    encodes a step: the meaning encoder for the meaning side and the attribute encoder for the
    attribute side (the two views of a two-view encoder), so the similarities are in the currency
    of the kernels the thresholds are compared against.

    With both overrides set nothing is read or encoded. Returns the calibration dict of
    ``calibrate_thresholds``.
    """
    gammas = list(gammas)
    if attribute_override is not None and meaning_override is not None:
        logging.info('Embedding-baseline thresholds: both cuts pinned by flag, no calibration.')
        return emb_baselines.calibrate_thresholds({g: None for g in gammas}, None, [],
                                                  offsets=offsets, criterion=criterion,
                                                  attribute_override=attribute_override,
                                                  meaning_override=meaning_override)
    if not test_data_path or not os.path.exists(test_data_path):
        raise FileNotFoundError(
            f"--emb_baselines ccp chooses its two thresholds on a file of labelled sentence "
            f"pairs, and '{test_data_path}' does not exist. Point --emb_baseline_calibration "
            f"at one (JSON lines with sentence1 / sentence2 / score; the finetuning test "
            f"split has this format), or pin both cuts with --emb_baseline_meaning_threshold "
            f"and --emb_baseline_attribute_threshold.")

    first, second, scores = emb_baselines.load_calibration_pairs(test_data_path)
    sentences = first + second
    half = len(first)

    flat = encode_batched(emb_model, sentences, batch_size, emb_model_id)
    if view_layout:
        attribute_flat, meaning_flat = split_views(flat, view_layout)
    else:
        meaning_flat = flat
        attribute_flat = (flat if attribute_model is emb_model
                      else encode_batched(attribute_model, sentences, batch_size, emb_model_id))

    meaning_sims = ({g: emb_baselines.pair_similarities(meaning_flat[:half], meaning_flat[half:], gamma=g)
                     for g in gammas} if meaning_override is None else {g: None for g in gammas})
    attribute_sims = (emb_baselines.pair_similarities(attribute_flat[:half], attribute_flat[half:], gamma=attribute_gamma)
                  if attribute_override is None else None)
    calibration = emb_baselines.calibrate_thresholds(
        meaning_sims, attribute_sims, scores, grid_mode=grid_mode, offsets=offsets,
        criterion=criterion, attribute_override=attribute_override, meaning_override=meaning_override)
    calibration['test_data_path'] = test_data_path
    return calibration


def uq_pipe(ems_meaning, ems_attribute, metric, cluster_ids, topic_ids, probs,
            number_masks=None, function_masks=None, punctuation_masks=None,
            restrict_function_kernel=False, capitalized_masks=None, uniform_probs=False):
    """One metric config over a generation's steps.

    ``cluster_ids`` / ``topic_ids`` are SE's per-step meaning and attribute classes
    (``generate_semantic_subsequence_ids``); the VNE configs read the embeddings.

    ``uniform_probs`` (``--use_uniform``) hands the VNE estimators uniform weights, 1/n per
    alternative of a step, in place of ``probs``; SE is unaffected by it.

    ``metric['gamma']`` is the meaning kernel's width; ``metric.get('gamma_attribute')`` gives the
    attribute kernel its own (``'cos'`` or an RBF gamma), and unset it shares ``gamma`` (see
    ``metric_specs.attribute_kernel_gamma``).
    """
    if metric['name'] == "se":
        entropies_meaning, entropies_attribute, entropies_cond, entropies_joint = compute_se_across_subsequences(cluster_ids_across_steps=cluster_ids, probs = probs, topics = topic_ids)
    if metric['name'] == "vne":
        if uniform_probs:
            probs = uniform_weights(probs)
        def kernel_for(gamma):
            if gamma is None:
                return lambda x, y: cosine_similarity(x, y)
            return lambda x, y: metrics.pairwise.rbf_kernel(x, y, gamma=gamma)

        # Meaning kernel from `gamma`; the attribute kernel (attribute entropy and the attribute factor
        # of the joint) from `gamma_attribute` when the config sets it, else the same one.
        kernel = kernel_for(metric['gamma'])
        gamma_attribute = attribute_kernel_gamma(metric)
        kernel_attribute = kernel if metric.get('gamma_attribute') is None else kernel_for(gamma_attribute)

        # `targeted` selects how function words are treated: 'low' and 'equidistant'
        # both apply the number/function-word/punctuation masks and differ only in the
        # function-word block; None applies no token-type mask at all.
        targeted = metric['targeted']
        if targeted is not None and targeted not in FUNCTION_MODES:
            raise ValueError(f"metric['targeted'] must be None or one of "
                             f"{FUNCTION_MODES}, got {targeted!r}")
        # `type_gate` adds the cross-type hard check to the attribute kernel; it reads the
        # token-type masks, so it needs a targeted config.
        type_gate = metric.get('type_gate')
        if type_gate not in TYPE_GATES:
            raise ValueError(f"metric['type_gate'] must be one of {TYPE_GATES}, got {type_gate!r}")
        if type_gate is not None and targeted is None:
            raise ValueError("metric['type_gate'] needs the token-type masks: set "
                             "metric['targeted'] to 'low' or 'equidistant'")
        # `name_mask` switches on the name / title rule; it reads the per-step capitalized
        # masks (utils.token_types.build_capitalized_ids), which the caller has to pass.
        name_mask = metric.get('name_mask')
        if name_mask not in NAME_MASKS:
            raise ValueError(f"metric['name_mask'] must be one of {NAME_MASKS}, got {name_mask!r}")
        if name_mask is not None:
            if targeted is None:
                raise ValueError("metric['name_mask'] needs a targeted config ('low' / 'equidistant')")
            if capitalized_masks is None:
                raise ValueError("metric['name_mask'] needs capitalized_masks "
                                 "(utils.token_types.build_capitalized_ids per step)")
        caps = capitalized_masks if name_mask is not None else None

        # Diffusion time of the heat kernel, set per side: the meaning kernel takes
        # `gamma_diff_meaning`, the attribute kernel `gamma_diff_attribute`. Either may be
        # None, which leaves that side as the raw kernel.
        gamma_diff_meaning = metric['gamma_diff_meaning']
        gamma_diff_attribute = metric['gamma_diff_attribute']

        if targeted is not None:
            entropies_meaning, entropies_attribute, entropies_cond, entropies_joint = compute_vne_across_subsequences(
                ems_meaning, ems_attribute, probs = probs, kernel = kernel,
                kernel_attribute = kernel_attribute, mode = metric['combination'],
                gamma_diff_meaning=gamma_diff_meaning, gamma_diff_attribute=gamma_diff_attribute,
                number_masks=number_masks, function_masks=function_masks, punctuation_masks=punctuation_masks,
                function_mode=targeted, restrict_function_kernel=restrict_function_kernel,
                type_gate=type_gate, capitalized_masks=caps)
        else:
            entropies_meaning, entropies_attribute, entropies_cond, entropies_joint = compute_vne_across_subsequences(
                            ems_meaning, ems_attribute, probs = probs, kernel = kernel,
                            kernel_attribute = kernel_attribute, mode = metric['combination'],
                            gamma_diff_meaning=gamma_diff_meaning, gamma_diff_attribute=gamma_diff_attribute,
                            number_masks=None, function_masks=None, punctuation_masks=None)

    return entropies_meaning, entropies_attribute, entropies_cond, entropies_joint


def main(args):
    """
    Computes token-level uncertainty measures for pre-generated LLM answers.

    For each generation and each step, produces:

    - Semantic Entropy (SE): meaning, attribute, conditional (meaning - attribute) and joint.
    - Attribute-conditional von Neumann Entropy (VNE) under every kernel configuration of the
      grid (``--vne_grid_gammas`` x token-type mask variants), computed with the meaning
      and the attribute encoder: meaning, attribute, joint and conditional (joint - attribute).
    - Negative log-probability of the emitted token and the entropy of the step's
      top-n distribution.
    - With ``--baselines``: CCP, Semantic Density and KLE from the NLI model's relations
      between the step's alternatives, and TokenSAR from a similarity model.
    - With ``--emb_baselines``: CCP, Semantic Density and KLE from the kernels of the
      meaning and attribute encoders.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments (``utils.utils.get_parser``). Expected fields:
        - model_id (str): HuggingFace model ID of the generation LLM (its tokenizer).
        - emb_model_id (str): SentenceTransformer model ID of the meaning encoder.
        - emb_model_id_deltas (str): SentenceTransformer model ID of the attribute encoder.
        - ellm_model_id (str): Model ID of the NLI model (SE and the NLI baselines).
        - baselines / emb_baselines (list): which baselines to score; unset = none.
        - function_masking (list): function-word treatment(s) of every estimator; unset =
          the baselines as published, the VNE grid in 'low'.
        - exp_name (str): Experiment name prefix used in filenames.
        - dataset (str): Dataset identifier used to locate the generations file.
        - task_type (str): 'qa' embeds the whole decoded alternative, 'bio' its last sentence.
        - n (int): Number of alternatives per step.
        A caller can also hand ``main`` its own ``metrics`` list (the tests do), which
        takes precedence over the grid built from the ``--vne_grid_*`` flags.
    """
    model_id = args.model_id
    emb_model_id = args.emb_model_id
    emb_model_id_deltas = args.emb_model_id_deltas
    ellm_model_id = args.ellm_model_id
    exp_name = args.exp_name
    ds_name = args.dataset
    task_type = args.task_type
    n = args.n

    ensure_nltk_data()
    timer = StageTimer(enabled=not getattr(args, 'no_timing', False))
    with timer.track('load_generations'):
        generations = load(f'{exp_name}_{ds_name}_generations.pkl')
    limit = getattr(args, 'limit', None)
    if limit is not None:
        generations = generations[:limit]

    logging.info('Dataset loaded!')
    logging.info(type(generations))
    uqs_selection = []

    emb_batch_size = getattr(args, 'emb_batch_size', 256)
    emb_fp16 = getattr(args, 'emb_fp16', False)

    # --baselines: the published estimators scored next to SE and the VNE grid. CCP,
    # Semantic Density and KLE read the NLI model (--ellm_model_id, the one SE uses);
    # TokenSAR reads a similarity model of its own (--token_sar_model).
    baseline_names = parse_baselines(getattr(args, 'baselines', None))
    nli_baselines = [b for b in baseline_names if b in NLI_BASELINES]
    ccp_nli_context = getattr(args, 'ccp_nli_context', 'no_context')
    ccp_stopwords = getattr(args, 'ccp_stopwords', 'vne')
    if ccp_stopwords not in CCP_STOPWORD_FNS:
        raise ValueError(f'--ccp_stopwords must be one of {list(CCP_STOPWORD_FNS)}, got {ccp_stopwords!r}')
    # Which steps CCP skips as function words (CCP = 1, no NLI there): a predicate on the
    # generated token's string, or None for 'vne' = the step's token-type mask at the
    # generated token, the rule and the list the VNE kernel masking uses.
    ccp_stopword_fn = CCP_STOPWORD_FNS[ccp_stopwords]
    sd_weighting = getattr(args, 'semantic_density_weighting', 'token')
    kle_t = getattr(args, 'kle_t', 0.3)
    kle_symmetrize = getattr(args, 'kle_symmetrize', 'both_directions')
    # What a cached set of relations depends on besides the NLI model: relations cached
    # under other settings are derived again rather than reused.
    relation_settings = {'ccp': {'nli_context': ccp_nli_context, 'stopwords': ccp_stopwords},
                         'semantic_density': {},
                         'kle': {'symmetrize': kle_symmetrize}}

    def cached_relations(entry, baseline):
        """The relations of ``baseline`` in one NLI-cache entry, or None when the entry
        has none or they were derived under other settings."""
        relations = entry.get(RELATION_KEYS[baseline])
        if relations is None:
            return None
        if (entry.get('relation_settings') or {}).get(baseline) != relation_settings[baseline]:
            return None
        return relations

    # SE's semantic classes and the baselines' NLI relations are either derived here or
    # reloaded from a previous run.
    se_cluster_mode = getattr(args, 'se_cluster_mode', 'all_pairs')
    nli_clusters_path = getattr(args, 'nli_clusters_path', None) or f'{exp_name}_{ds_name}_nli_clusters.pkl'
    reuse_nli_clusters = getattr(args, 'reuse_nli_clusters', False)
    nli_cache_changed = not reuse_nli_clusters
    if reuse_nli_clusters:
        nli_clusters = load(nli_clusters_path)
        logging.info(f'Reusing {len(nli_clusters)} cached NLI cluster entries from {nli_clusters_path}.')
        # The cache may predate a baseline (or hold its relations under other settings);
        # then the NLI model is needed after all, for those relations only.
        missing = [b for b in nli_baselines
                   if any(cached_relations(entry, b) is None for entry in nli_clusters[:len(generations)])]
        if missing:
            logging.info(f'The cache holds no usable relations for {missing}; they are derived '
                         f'with {ellm_model_id} and added to it.')
    else:
        nli_clusters = []
        missing = []
    if reuse_nli_clusters and not missing:
        ellm = None
    else:
        ellm = NLI(model_id=ellm_model_id, fp16=getattr(args, 'nli_fp16', False),
                   batch_size=getattr(args, 'nli_batch_size', 64), timer=timer)
        logging.info(f'Deriving NLI relations with {ellm_model_id} on {ellm.device}.')

    emb_model = load_embedder(emb_model_id, fp16=emb_fp16)

    # A two-view model ('nested' or 'disjoint') carries both views in one embedding,
    # so the deltas model is never queried; when both ids are identical the same
    # encodings serve both roles. Either way, skip loading/running a second encoder.
    view_layout = embedding_layout(emb_model_id)
    use_nested = view_layout is not None
    if use_nested or emb_model_id_deltas == emb_model_id:
        emb_model_deltas = emb_model
    else:
        emb_model_deltas = load_embedder(emb_model_id_deltas, fp16=emb_fp16)

    # TokenSAR: one similarity-model call per generated token, so the model is loaded
    # only when the baseline is asked for and timed as its own stage.
    if 'token_sar' not in baseline_names:
        sar_model = None
    else:
        sar_model_type = getattr(args, 'token_sar_model_type', 'cross-encoder')
        sar_model_id = getattr(args, 'token_sar_model', 'cross-encoder/stsb-roberta-large')
        sar_model_name = sar_model_id
        # A bi-encoder that is the run's meaning encoder is not loaded twice; any other
        # bi-encoder goes through load_embedder, so a Gemma encoder gets its task prefix
        # and a finetuned one its adapter check either way.
        if sar_model_type == 'bi-encoder' and sar_model_id == emb_model_id:
            sar_model_id = emb_model
        elif sar_model_type == 'bi-encoder':
            sar_model_id = load_embedder(sar_model_id, fp16=emb_fp16)
        with timer.track('token_sar_load'):
            sar_model = TokenRelevanceModel(model_id=sar_model_id, model_type=sar_model_type,
                                            batch_size=getattr(args, 'token_sar_batch_size', 32),
                                            fp16=emb_fp16)
        logging.info(f"TokenSAR relevance model '{sar_model_name}' ({sar_model_type}) "
                     f"on {sar_model.device}.")

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # --function_masking: one function-word treatment for every estimator (see
    # uncertainty.function_masking). None = the baselines as published. One mode (the
    # usual run) or several: the first mode is the run's `function_masking` and fills the
    # usual record keys, the others are scored into per-mode twins.
    function_masking_arg = getattr(args, 'function_masking', None)
    function_masking_modes = parse_function_masking_modes(function_masking_arg)
    function_masking = function_masking_modes[0]

    # SE plus the VNE grid: per gamma the plain config, the cross-type gate on the attribute
    # kernel (uncertainty.vne.TYPE_GATES), the name / title rule on both kernels
    # (uncertainty.vne.NAME_MASKS), and both. --vne_grid_gammas / --vne_grid_targeted
    # (one mode or several, e.g. `none low`: one plain config per mode) pick the grid; a
    # caller can also hand main() its own metric list (the tests do), which takes
    # precedence. --vne_grid_attribute_gammas gives the attribute kernel its own widths: the
    # configs then run over every (meaning gamma, attribute gamma) pair; unset, the attribute
    # kernel shares the meaning one.
    # --vne_grid_targeted unset: the VNE grid follows --function_masking when that is
    # given ('none' included), so one flag aligns every method; else 'low'.
    grid_targeted = getattr(args, 'vne_grid_targeted', None)
    if grid_targeted is None:
        grid_targeted = ([mode_label(m) for m in function_masking_modes]
                         if function_masking_arg is not None else DEFAULT_TARGETED)
    metrics = getattr(args, 'metrics', None) or default_metrics(
        gammas=getattr(args, 'vne_grid_gammas', DEFAULT_GAMMAS),
        targeted=grid_targeted,
        attribute_gammas=getattr(args, 'vne_grid_attribute_gammas', None))
    logging.info(f'{len(metrics)} metric configs: ' + ', '.join(metric_stage_name(m) for m in metrics))
    if function_masking_arg is not None:
        logging.info(f"--function_masking {[mode_label(m) for m in function_masking_modes]}: "
                     f"SE and the baselines are masked during quantification "
                     f"(uncertainty.function_masking); VNE grid mode(s): {grid_targeted}.")
    # --use_uniform: the VNE estimators weight a step's alternatives 1/n each instead of
    # by probability (uq_pipe's `uniform_probs`); everything else keeps the real probs.
    use_uniform = bool(getattr(args, 'use_uniform', False))
    if use_uniform:
        logging.info('VNE weights: uniform (1/n per alternative), --use_uniform.')

    # Function-word alternatives carry no attribute, so a targeted VNE config fills
    # their kernel rows from the masking rule and never looks at their embedding.
    # When no config in the run needs those rows, they never reach the encoder --
    # ~22% of the alternatives on longfact.
    # --emb_baselines: CCP / Semantic Density / KLE from the encoders' kernels instead of
    # the NLI model (uncertainty.embedding_baselines). They read the masked meaning kernel
    # of each meaning gamma the way the VNE configs build it; CCP also reads the attribute
    # kernel and two thresholds, chosen on a file of labelled pairs.
    emb_baseline_names = emb_baselines.parse_baselines(getattr(args, 'emb_baselines', None))
    emb_baseline_gammas = []
    emb_baseline_modes = []
    emb_baseline_calibration = None
    emb_attribute_gamma = parse_gamma(getattr(args, 'emb_baseline_attribute_gamma', None) or 'cos')
    emb_attribute_kernel = emb_baselines.kernel_for(emb_attribute_gamma)
    if emb_baseline_names:
        # The function-word treatment of their kernels: --emb_baseline_targeted when
        # given, else the baselines' own (--function_masking, every mode of the run),
        # else the first mode of the plain VNE configs.
        mode_arg = getattr(args, 'emb_baseline_targeted', None)
        if mode_arg is not None:
            emb_baseline_modes = parse_targeted(mode_arg)
        elif function_masking_arg is not None:
            emb_baseline_modes = list(function_masking_modes)
        else:
            emb_baseline_modes = parse_targeted(grid_targeted)[:1]
        gammas_arg = getattr(args, 'emb_baseline_gammas', None)
        if gammas_arg:
            emb_baseline_gammas = parse_gammas(gammas_arg)
        else:
            for m in metrics:
                if m['name'] == 'vne' and not any(m['gamma'] == g for g in emb_baseline_gammas):
                    emb_baseline_gammas.append(m['gamma'])
        if not emb_baseline_gammas:
            raise ValueError('--emb_baselines needs a meaning kernel: the run has no VNE config '
                             'to take one from, pass --emb_baseline_gammas.')
        if 'ccp' in emb_baseline_names:
            with timer.track('emb_baselines/calibrate'):
                emb_baseline_calibration = load_embedding_baseline_thresholds(
                    emb_baseline_gammas, emb_model, emb_model_id,
                    attribute_model=emb_model_deltas, attribute_gamma=emb_attribute_gamma,
                    test_data_path=getattr(args, 'emb_baseline_calibration', None),
                    grid_mode=getattr(args, 'emb_baseline_attribute_grid', None) or 'scalar',
                    attribute_override=emb_baselines.parse_attribute_threshold(
                        getattr(args, 'emb_baseline_attribute_threshold', None)),
                    meaning_override=getattr(args, 'emb_baseline_meaning_threshold', None),
                    batch_size=emb_batch_size, view_layout=view_layout)
            print(emb_baselines.format_calibration(emb_baseline_calibration))
            logging.info(emb_baselines.format_calibration(emb_baseline_calibration))
        logging.info(f"--emb_baselines {emb_baseline_names}: scored from the "
                     f"{[emb_baselines.kernel_label(g) for g in emb_baseline_gammas]} meaning "
                     f"kernel(s), function-word mode(s) {[mode_label(m) for m in emb_baseline_modes]}"
                     + ('' if None not in emb_baseline_modes
                        else ' (raw kernels: every alternative is encoded)') + '.')

    force_skip_function_embeddings = getattr(args, 'vne_skip_function_embeddings', False)
    embedding_blockers = function_embedding_blockers(metrics)
    if emb_baseline_names and None in emb_baseline_modes:
        # The raw kernels of the embedding baselines read every row, function words included.
        embedding_blockers = embedding_blockers + [
            ('embedding baselines', 'their function-word mode is none: they read the raw kernel')]
    cluster_modes = targeted_modes(metrics)
    if force_skip_function_embeddings and embedding_blockers:
        raise ValueError(
            "--vne_skip_function_embeddings was passed, but these configs read the "
            "function-word embeddings: "
            + "; ".join(f'{name} ({why})' for name, why in embedding_blockers)
            + ". Drop them from `metrics` or drop the flag.")
    if force_skip_function_embeddings and not cluster_modes:
        # Not an error -- an SE-only run is a legitimate thing to ask for -- but the
        # flag cannot do anything, and saying so beats a silent no-op.
        logging.warning('--vne_skip_function_embeddings has nothing to act on: no VNE '
                        'config in this run is targeted. The embeddings are still '
                        'computed.')
    skip_function_embeddings = bool(cluster_modes) and not embedding_blockers
    if skip_function_embeddings:
        logging.info(f'Skipping the embedding pass for function-word alternatives: every '
                     f'VNE config is targeted ({"/".join(cluster_modes)}), so their kernel '
                     f'rows come from the masking rule.')
    elif embedding_blockers:
        logging.info('Embedding every alternative; these configs need the function-word '
                     'rows: ' + "; ".join(f'{name} ({why})' for name, why in embedding_blockers)
                     + '. Pass --vne_skip_function_embeddings to make this an error.')
    n_skipped = 0
    n_alternatives = 0

    for e, element in enumerate(generations):
        timer.set_generation(e)
        logging.info(element['generated_text'])
        example = element['example']
        question = example['question']
        step_sequences = element['step_sequences']
        generated_words = element['gen_words']
        generated_tokens = element['gen_tokens']
        gen_ids = element['gen_ids']
        generated_text = element['generated_text']
        with timer.track('subsequences', items=len(step_sequences)):
            seq_tokens_selection = generate_subsequences(step_sequences, tokenizer, gen_ids, sampling_k = n, scaling_p = None, selection_p = 0.90, method = "top_k", question = question)

        # Index of the actually-generated ('chosen') alternative per step, aligned with
        # the alternative ordering used everywhere below.
        chosen_ids = [chosen_index(s) for s in seq_tokens_selection]

        # Per-step number / function-word / punctuation masks over the alternatives,
        # aligned with the ems / probs ordering, for the VNE kernel masking. They are read
        # off the step's token strings alone and built first: CCP's stop-word skip and the
        # embedding pass below (which alternatives it may leave out) both need the
        # function-word mask.
        number_masks = []
        capitalized_masks = []   # name / title ids per step (metric['name_mask'])
        function_masks = []
        punctuation_masks = []
        with timer.track('embed/token_type_masks', items=len(seq_tokens_selection)):
            for s_index, s in enumerate(seq_tokens_selection):
                num_mask, func_mask, punct_mask = build_token_type_masks(s, s_index)
                number_masks.append(num_mask)
                capitalized_masks.append(build_capitalized_ids(s, s_index))
                function_masks.append(func_mask)
                punctuation_masks.append(punct_mask)
        # Per step: does CCP skip it (the generated token is a function word)?
        if ccp_stopword_fn is None:
            ccp_stopword_steps = generated_function_mask(chosen_ids, function_masks,
                                                         len(seq_tokens_selection))
        else:
            ccp_stopword_steps = []
            for s, chosen in zip(seq_tokens_selection, chosen_ids):
                token_strs = s.get('alternative_tokens_str')
                chosen_token = (token_strs[chosen] if token_strs
                                else s['alternative_sequence_decoded'][chosen])
                ccp_stopword_steps.append(bool(ccp_stopword_fn(chosen_token)))

        # One (premise, hypothesis) cache per generation while the NLI baselines run: SE,
        # CCP, Semantic Density and KLE each build their own pair set, and a pair one of
        # them already scored is not pushed through the model again.
        with (ellm.pair_cache() if ellm is not None and nli_baselines else nullcontext()):
            # --- SE: semantic classes (timed under 'se_clustering') ---
            if reuse_nli_clusters:
                cache_entry = nli_clusters[e]
                cluster_ids_across_steps = cache_entry['cluster_ids_across_steps']
                topic_ids_across_steps = cache_entry['topic_ids_across_steps']
                probs = cache_entry['probs']
                current_cluster_ids_across_steps = cache_entry['current_cluster_ids_across_steps']
                current_topic_ids_across_steps = cache_entry['current_topic_ids_across_steps']
                topic_matrix_across_steps_nli = cache_entry['topic_matrix_across_steps_nli']
            else:
                with timer.track('se_clustering', items=len(seq_tokens_selection)):
                    cluster_ids_across_steps, topic_ids_across_steps, probs, current_cluster_ids_across_steps, current_topic_ids_across_steps, topic_matrix_across_steps_nli = generate_semantic_subsequence_ids(seq_tokens=seq_tokens_selection, question = question, ellm=ellm, tokenizer=tokenizer, timer=timer, stage_prefix='se', mode=se_cluster_mode, transitive_closure=getattr(args, 'se_transitive_closure', True))
                cache_entry = {'cluster_ids_across_steps' : cluster_ids_across_steps,
                               'topic_ids_across_steps' : topic_ids_across_steps,
                               'probs': probs,
                               'current_cluster_ids_across_steps' : current_cluster_ids_across_steps,
                               'current_topic_ids_across_steps' : current_topic_ids_across_steps,
                               'topic_matrix_across_steps_nli' : topic_matrix_across_steps_nli,
                               'ccp_relations' : None,
                               'semantic_density_relations' : None,
                               'kle_relations' : None,
                               'relation_settings' : {}}
                nli_clusters.append(cache_entry)

            # --- the NLI baselines' relations: each estimator's own pairs, in the order
            # of their coverage (CCP and Semantic Density stay in the generated token's
            # row, KLE needs every ordered pair and pays only for what is left) ---
            relations = {}
            for baseline in NLI_BASELINES:
                if baseline not in nli_baselines:
                    relations[baseline] = None
                    continue
                cached = cached_relations(cache_entry, baseline) if reuse_nli_clusters else None
                if cached is not None:
                    relations[baseline] = cached
                    continue
                with timer.track(RELATION_KEYS[baseline], items=len(seq_tokens_selection)):
                    if baseline == 'ccp':
                        # Every alternative against the generated token, both directions.
                        relations[baseline] = compute_ccp_relations(
                            seq_tokens=seq_tokens_selection, question=question, ellm=ellm,
                            chosen_ids=chosen_ids, nli_context=ccp_nli_context,
                            stopword_fn=None, stopword_steps=ccp_stopword_steps,
                            timer=timer, stage_prefix='ccp')
                    elif baseline == 'semantic_density':
                        # The forward direction of those pairs, as soft probabilities.
                        relations[baseline] = compute_semantic_density_relations(
                            seq_tokens=seq_tokens_selection, question=question, ellm=ellm,
                            chosen_ids=chosen_ids, timer=timer, stage_prefix='semantic_density')
                    else:
                        # All ordered pairs of the step's alternatives.
                        relations[baseline] = compute_kle_relations(
                            seq_tokens=seq_tokens_selection, question=question, ellm=ellm,
                            timer=timer, stage_prefix='kle', symmetrize=kle_symmetrize)
                cache_entry[RELATION_KEYS[baseline]] = relations[baseline]
                cache_entry.setdefault('relation_settings', {})[baseline] = relation_settings[baseline]
                nli_cache_changed = True

        ems_attribute = []
        ems_meaning = []
        probs = []

        # Build the sentences for every step first, then embed the whole generation
        # in a single batched pass per model (see encode_batched).
        with timer.track('embed/prepare_sentences', items=len(seq_tokens_selection)):
            step_sentences = []
            for s in seq_tokens_selection:
                if task_type != 'qa':
                    try:
                        sentences = [nltk.sent_tokenize(text)[-1] for text in s['alternative_sequence_decoded']]
                    except Exception:
                        sentences = list(s['alternative_sequence_decoded'])
                else:
                    sentences = list(s['alternative_sequence_decoded'])
                if question is not None:
                    sentences = [question + ' ' + text for text in sentences]
                step_sentences.append(sentences)

            # Which alternatives actually reach the encoder. Under the skip, the
            # function-word ones do not: their kernel rows are written by the
            # masking rule, so nothing downstream reads their embedding.
            if skip_function_embeddings:
                encode_masks = [np.ones(len(sentences), dtype=bool) if func_mask is None
                                else ~np.asarray(func_mask, dtype=bool)
                                for sentences, func_mask in zip(step_sentences, function_masks)]
            else:
                encode_masks = [np.ones(len(sentences), dtype=bool) for sentences in step_sentences]

            flat_sentences = [text
                              for sentences, keep in zip(step_sentences, encode_masks)
                              for text, keep_it in zip(sentences, keep) if keep_it]
            bounds = np.cumsum([0] + [int(keep.sum()) for keep in encode_masks])
            n_skipped += sum(len(keep) - int(keep.sum()) for keep in encode_masks)
            n_alternatives += sum(len(keep) for keep in encode_masks)

        with timer.track('embed/meaning', items=len(flat_sentences)):
            ems_meaning_flat = encode_batched(emb_model, flat_sentences, emb_batch_size, emb_model_id)
        if use_nested:
            # One encoding carries both views; the layout says which block is which.
            ems_attribute_flat, ems_meaning_flat = split_views(ems_meaning_flat, view_layout)
        elif emb_model_deltas is emb_model:
            ems_attribute_flat = ems_meaning_flat
        else:
            with timer.track('embed/attribute', items=len(flat_sentences)):
                ems_attribute_flat = encode_batched(emb_model_deltas, flat_sentences, emb_batch_size, emb_model_id)

        with timer.track('embed/scatter', items=len(seq_tokens_selection)):
            for s_index, s in enumerate(seq_tokens_selection):
                ems_meaning.append(scatter_encoded(ems_meaning_flat, bounds, encode_masks, s_index))
                ems_attribute.append(scatter_encoded(ems_attribute_flat, bounds, encode_masks, s_index))
                probs.append(s['alternative_token_probs'])

        # --function_masking: SE and the baselines read the same per-step function-word
        # masks the VNE kernel does, each through its own relation. The NLI relations
        # cached above stay raw; only what the estimators consume is rewritten -- once per
        # mode of the run (several modes: the first fills the usual record keys, the
        # others the per-mode twins under 'function_masked').
        def masked_inputs(mode):
            """What SE and the NLI baselines consume under ``mode`` (``None`` = as published)."""
            inputs = {'partitions': (cluster_ids_across_steps, topic_ids_across_steps),
                      'ccp': relations['ccp'], 'semantic_density': relations['semantic_density'],
                      'kle': relations['kle']}
            if mode is None:
                return inputs
            with timer.track('function_masking', items=len(seq_tokens_selection)):
                inputs['partitions'] = mask_se_partitions(
                    cluster_ids_across_steps, topic_ids_across_steps, function_masks, mode)
                if inputs['ccp'] is not None:
                    inputs['ccp'] = mask_ccp_relations(inputs['ccp'], function_masks, mode)
                if inputs['semantic_density'] is not None:
                    inputs['semantic_density'] = mask_semantic_density_relations(
                        inputs['semantic_density'], function_masks, mode)
                if inputs['kle'] is not None:
                    inputs['kle'] = mask_kle_relations(inputs['kle'], function_masks, mode)
            return inputs

        inputs_by_mode = {mode: masked_inputs(mode) for mode in function_masking_modes}
        first_inputs = inputs_by_mode[function_masking]

        metrics_results = []

        for metric in metrics:
            name = metric_name(metric)
            with timer.track(f'metric/{metric_stage_name(metric)}', items=len(seq_tokens_selection)):
                entropies_meaning, entropies_attribute, entropies_cond, entropies_joint = uq_pipe(ems_meaning=ems_meaning, ems_attribute= ems_attribute, metric = metric, cluster_ids = first_inputs['partitions'][0], topic_ids = first_inputs['partitions'][1], probs = probs, number_masks = number_masks, function_masks = function_masks, punctuation_masks = punctuation_masks, restrict_function_kernel = True, capitalized_masks = capitalized_masks, uniform_probs = use_uniform)
            metrics_results.append({
                'metric' : name,
                'entropies_meaning' : entropies_meaning,
                'entropies_attribute' : entropies_attribute,
                'entropies_cond' :entropies_cond,
                'entropies_joint' :entropies_joint,
            })

        # --- TokenSAR's similarity pass is the expensive, mode-independent part: once per
        # generation ('token_sar_relevance'), then weighted per mode below ---
        token_sar_similarity_raw = log_likelihoods = generated_function = None
        if sar_model is not None:
            with timer.track('token_sar_relevance', items=len(gen_ids)):
                token_sar_similarity_raw = token_similarities(question, gen_ids, tokenizer, sar_model,
                                                              timer=timer, stage_prefix='token_sar')
            log_likelihoods = greedy_log_likelihoods(step_sequences, gen_ids)
            generated_function = generated_function_mask(chosen_ids, function_masks, len(gen_ids))

        def score_baselines(mode, inputs):
            """Every single-score baseline under one function-word mode (``None`` where it
            was not asked for). 'metric/*' is only the arithmetic over the relations
            derived above; the NLI passes are timed under '*_relations'."""
            out = {}
            # CCP: P(entail) / (P(entail) + P(contra)) over the alternatives, judged
            # against the generated token. Higher = more confident.
            out['ccp'] = None
            if inputs['ccp'] is not None:
                with timer.track('metric/ccp', items=len(seq_tokens_selection)):
                    out['ccp'] = calc_ccp(inputs['ccp'], probs)
            # Semantic Density: probability-weighted mean of the soft semantic kernel
            # 1 - (P(contra) + P(neutral)/2) between the generated token and its
            # alternatives. Higher = more confident.
            out['semantic_density'] = None
            if inputs['semantic_density'] is not None:
                with timer.track('metric/semantic_density', items=len(seq_tokens_selection)):
                    out['semantic_density'] = list(calc_semantic_density(
                        inputs['semantic_density'],
                        semantic_density_weights(seq_tokens_selection, sd_weighting)))
            # KLE: von Neumann entropy of the heat kernel of the step's semantic graph.
            out['kle'] = None
            if inputs['kle'] is not None:
                with timer.track('metric/kle', items=len(seq_tokens_selection)):
                    out['kle'] = list(calc_kle(inputs['kle'], t=kle_t, probs=probs))
            # TokenSAR: relevance-weighted negative log-likelihood per generated token.
            # Under a mode a generated function word's relevance is the kernel's low.
            out['token_sar'] = out['token_sar_relevance'] = out['token_sar_similarity'] = None
            if sar_model is not None:
                with timer.track('metric/token_sar', items=len(gen_ids)):
                    token_sar_similarity = token_sar_similarity_raw
                    if mode is not None:
                        token_sar_similarity = mask_token_similarities(
                            token_sar_similarity, generated_function, mode)
                    out['token_sar'] = list(token_level_sar_scores({
                        'greedy_log_likelihoods': [log_likelihoods],
                        'token_similarity': [token_sar_similarity],
                    })[0])
                out['token_sar_relevance'] = list(1.0 - token_sar_similarity)
                out['token_sar_similarity'] = list(token_sar_similarity)
            return out

        baselines_by_mode = {mode: score_baselines(mode, inputs_by_mode[mode])
                             for mode in function_masking_modes}
        first = baselines_by_mode[function_masking]
        # SE under the other modes: its four entropies from that mode's partitions, stored
        # as the SE spec with its 'targeted' key set (stage 'se_targeted-<mode>').
        for mode in function_masking_modes[1:]:
            spec = dict(SE_METRIC, targeted=mode_label(mode))
            partitions = inputs_by_mode[mode]['partitions']
            with timer.track(f'metric/{metric_stage_name(spec)}', items=len(seq_tokens_selection)):
                e_m, e_c, e_cond, e_j = compute_se_across_subsequences(
                    cluster_ids_across_steps=partitions[0], probs=probs, topics=partitions[1])
            metrics_results.append({'metric': metric_name(spec), 'stage': metric_stage_name(spec),
                                    'entropies_meaning': e_m, 'entropies_attribute': e_c,
                                    'entropies_cond': e_cond, 'entropies_joint': e_j})
        # The other modes' single-score baselines: {mode: {baseline: scores}}.
        function_masked = ({mode_label(mode): baselines_by_mode[mode]
                            for mode in function_masking_modes[1:]}
                           if len(function_masking_modes) > 1 else None)

        # --- --emb_baselines: KLE / Semantic Density / CCP from the same masked kernels
        # the VNE meaning side reads, under each meaning gamma and each function-word mode
        # (the columns carry the mode: '..._targeted-low_embedding') ---
        embedding_baseline_scores = embedding_baseline_config = None
        if emb_baseline_names:
            calibration = emb_baseline_calibration or {'attribute': None, 'meaning': {}}
            attribute_cut = calibration['attribute']['threshold'] if calibration.get('attribute') else None
            meaning_cuts = {g: entry['threshold'] for g, entry in calibration.get('meaning', {}).items()}
            embedding_baseline_scores = {}
            for emb_mode in emb_baseline_modes:
                with timer.track('metric/embedding_baselines', items=len(seq_tokens_selection)):
                    embedding_baseline_scores.update(emb_baselines.compute_embedding_baselines(
                        ems_meaning, ems_attribute, emb_attribute_kernel, probs, chosen_ids,
                        step_sentences, emb_baseline_gammas, emb_mode,
                        baselines=emb_baseline_names, attribute_threshold=attribute_cut,
                        meaning_thresholds=meaning_cuts, number_masks=number_masks,
                        function_masks=function_masks, punctuation_masks=punctuation_masks,
                        restrict_function_kernel=True, kle_t=kle_t,
                        sd_weights=semantic_density_weights(seq_tokens_selection, sd_weighting),
                        stopword_steps=ccp_stopword_steps))
            embedding_baseline_config = {
                'baselines': list(emb_baseline_names),
                'gammas': list(emb_baseline_gammas),
                'mode': (emb_baseline_modes[0] if len(emb_baseline_modes) == 1
                         else list(emb_baseline_modes)),
                'attribute_gamma': emb_attribute_gamma,
                'attribute_threshold': attribute_cut,
                'attribute_label': calibration['attribute']['label'] if calibration.get('attribute') else None,
                'meaning_thresholds': meaning_cuts,
                'meaning_labels': {g: entry['label'] for g, entry in calibration.get('meaning', {}).items()},
                'criterion': calibration.get('criterion'),
                'kle_t': kle_t,
                'kle_edge_scale': emb_baselines.KLE_EDGE_SCALE,
                'semantic_density_weighting': sd_weighting,
                'ccp_stopwords': ccp_stopwords,
            }

        uqs_selection.append({'question': example['question'],
                'gen_text' : generated_text,
                'gen_words': generated_words,
                'gen_tokens' : generated_tokens,
                'metrics_results' : metrics_results,
                # The function-word treatment of SE and the baselines (--function_masking;
                # None = as published). Under a mode the NLI-derived fields below are the
                # masked inputs the scores were computed from; the raw ones are in the
                # NLI cache.
                'function_masking' : function_masking,
                # Several modes in one run (--function_masking none low): the first fills
                # the keys below, the others are {mode: {baseline: scores}} here and SE's
                # twins are the 'se_targeted-<mode>' metrics_results entries.
                'function_masking_modes' : [mode_label(m) for m in function_masking_modes],
                'function_masked' : function_masked,
                # ----------------------------------------------------------
                'ln_probs_token' : [s['ln_prob'] for s in seq_tokens_selection],
                'entropies_token' : [s['entropy'] for s in seq_tokens_selection],
                'true_answer' : example['answer'],
                # --baselines (None where a baseline was not asked for). CCP and Semantic
                # Density are confidences (higher = more certain), KLE and TokenSAR
                # uncertainties. The (n, n) KLE matrices stay in the NLI cache.
                'ccp' : first['ccp'],
                'ccp_relations' : first_inputs['ccp'],
                'semantic_density' : first['semantic_density'],
                'semantic_density_relations' : first_inputs['semantic_density'],
                'kle' : first['kle'],
                'token_sar' : first['token_sar'],
                'token_sar_relevance' : first['token_sar_relevance'],
                'token_sar_similarity' : first['token_sar_similarity'],
                # --emb_baselines: {column: per-step scores} and how they were cut.
                'embedding_baselines' : embedding_baseline_scores,
                'embedding_baseline_config' : embedding_baseline_config,
                'seq_tokens' : seq_tokens_selection,
                'clusters_nli' : first_inputs['partitions'][1],
                'meaning_nli' : first_inputs['partitions'][0]
                })

    if skip_function_embeddings and n_alternatives:
        logging.info(f'Embedding pass saw {n_alternatives - n_skipped}/{n_alternatives} '
                     f'alternatives; {n_skipped} ({100 * n_skipped / n_alternatives:.1f}%) '
                     f'were function words and were never encoded.')

    tag = '_uniform' if use_uniform else ''   # keep a probability-weighted run's file intact
    if len(function_masking_modes) > 1:
        # Several modes in one file: every mode in the tag, 'none' spelled out.
        tag += '_fw-' + '-'.join(mode_label(m) for m in function_masking_modes)
    elif function_masking is not None:
        tag += f'_fw-{function_masking}'       # and the unmasked baselines' file
    save(uqs_selection, f'{exp_name}_{ds_name}_uqs{tag}.pkl')
    if nli_cache_changed:
        save(nli_clusters, nli_clusters_path)

    # Timing report. The 'se/*', 'ccp/*', ... stages are the breakdown *inside*
    # 'se_clustering', 'ccp_relations', ..., so they are excluded from the share
    # denominator to avoid double counting.
    timer.set_generation(None)
    nested_prefixes = ('se/', 'ccp/', 'semantic_density/', 'kle/', 'token_sar/')
    top_level = [s for s in timer.totals if not s.startswith(nested_prefixes)]
    timer.log_summary(total_stages=top_level,
                      title=f'\nStage timings ({len(generations)} generations)')

    def _stage_seconds(*stages):
        return sum(timer.totals[s]['seconds'] for s in stages if s in timer.totals)

    def _stage_items(stage):
        return timer.totals.get(stage, {}).get('items', 0)

    se_seconds = _stage_seconds('se_clustering', 'metric/se')
    vne_seconds = sum(v['seconds'] for s, v in timer.totals.items()
                      if s.startswith('metric/vne') or s.startswith('embed/'))
    print(f"\nSE   total: {se_seconds:8.2f}s  "
          f"(se_clustering {_stage_seconds('se_clustering'):.2f}s + metric/se {_stage_seconds('metric/se'):.2f}s; "
          f"NLI pairs requested -> scored: {_stage_items('se/nli/model')} -> {_stage_items('se/nli/forward')})")
    print(f"VNE  total: {vne_seconds:8.2f}s  (embedding passes + every metric/vne_* config)")
    logging.info(f'SE total {se_seconds:.1f}s; VNE total {vne_seconds:.1f}s.')
    # The baselines, each counted on its own: its relations (or similarity passes) plus
    # its arithmetic. 'requested -> scored' is what the per-generation pair cache saved:
    # the pairs an estimator asked for vs. the ones that reached the NLI model.
    for label, baseline in (('CCP', 'ccp'), ('SemDensity', 'semantic_density'), ('KLE', 'kle')):
        if baseline not in nli_baselines:
            continue
        seconds = _stage_seconds(RELATION_KEYS[baseline], f'metric/{baseline}')
        print(f"{label:<10} total: {seconds:8.2f}s  "
              f"({RELATION_KEYS[baseline]} {_stage_seconds(RELATION_KEYS[baseline]):.2f}s + "
              f"metric/{baseline} {_stage_seconds(f'metric/{baseline}'):.2f}s; NLI pairs requested "
              f"-> scored: {_stage_items(f'{baseline}/nli/model')} -> {_stage_items(f'{baseline}/nli/forward')})")
    if sar_model is not None:
        print(f"{'TokenSAR':<10} total: {_stage_seconds('token_sar_relevance', 'metric/token_sar'):8.2f}s  "
              f"(token_sar_relevance {_stage_seconds('token_sar_relevance'):.2f}s + "
              f"metric/token_sar {_stage_seconds('metric/token_sar'):.2f}s; "
              f"model load {_stage_seconds('token_sar_load'):.2f}s excluded)")
    if emb_baseline_names:
        print(f"{'EmbBaselines':<10} total: "
              f"{_stage_seconds('emb_baselines/calibrate', 'metric/embedding_baselines'):8.2f}s  "
              f"(calibrate {_stage_seconds('emb_baselines/calibrate'):.2f}s + "
              f"metric/embedding_baselines {_stage_seconds('metric/embedding_baselines'):.2f}s)")
    timings_path = getattr(args, 'timings_path', None) or f'{exp_name}_{ds_name}_timings.csv'
    timer.to_csv(timings_path)

    del emb_model
    del tokenizer
    print("Finished computing uncertainty measures for all generations.")


if __name__ == '__main__':
    parser = get_parser()
    args, unknown = parser.parse_known_args()
    logging.info('Starting new run with args: %s', args)

    if unknown:
        raise ValueError(f'Unkown args: {unknown}')

    logging.info('STARTING `compute_uncertainty`!')
    main(args)
