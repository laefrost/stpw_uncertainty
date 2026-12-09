"""Decode answers with the attribute-conditional strategies and the decoding baselines.

Decoding-strategy variant of ``generate_answers.py``: instead of sampling with
``generate_with_topk`` and analyzing the trajectory post-hoc, every token is
chosen by the strategy selected with ``--decoding_strategy``:

- ``mbr`` (default): the attribute-conditional Bayes-optimal (sample-restricted
  MBR) rule of Section 4.2, emitting argmin_j sum_i eta_i [K_C]_ji
  (1 - [K_M]_ji) over the RBF kernels of --mbr_gamma (K_C's own width via
  --mbr_gamma_attribute), and storing that minimum
  empirical Bayes risk as the generation's per-token uncertainty trajectory.
- ``mbr_original``: the unconditional MBR baseline -- the same risk with the
  attribute gate dropped, i.e. the candidate whose meaning the rest of the belief
  agrees with most. (Only under ``--mbr_gamma none`` is that the familiar
  "closest to the mean embedding"; the RBF kernel has no mean-embedding form.)
- ``mbr_attr``: attribute-aware MBR -- the ``mbr`` risk divided by the attribute
  mass it was taken over, R_j = sum_{i != j} w_i [K_C]_ji (1 - [K_M]_ji) /
  sum_{i != j} w_i [K_C]_ji with w = eta (uniform under
  --no-mbr_attr_weighted): the mean meaning distance from j to the other
  alternatives that share its attribute, +inf where none does. An alternative
  about something else no longer gets a risk of ~0 for it.
- ``cond_beam``: attribute-conditional beam search. Instead of collapsing the step
  to one token it keeps several, but only where that can help: a hypothesis
  branches only at steps whose attribute-conditional VNE H(M | C) over the top-N
  alternatives exceeds --cond_beam_vne_threshold, and it branches into the most
  probable alternative plus the set --cond_beam_branch_mode picks: either those
  whose total meaning distance to the rest is below
  --cond_beam_distance_threshold ('central'), or the top --cond_beam_max_branch
  by attribute-conditional dispersion d_j = sum_i K_C[j,i] (1 - K_M[j,i])
  ('diverse'), i.e. the alternatives that make the belief's attribute and mean
  something else by it. Elsewhere it emits the argmax and stays
  as narrow as it was, so the beam width is spent on the steps where the belief
  has settled on an attribute but not on what to say about it -- and always as an
  addition to the greedy continuation, never as a replacement for it. Pruning
  is on cumulative log-probability unless --cond_beam_risk_weight charges each
  token its Eq. 10 risk as well, which is what makes the branch rule and the
  pruning rule agree on what a good hypothesis is. H(M | C) is stored as the
  per-token uncertainty trajectory.
- ``cond_beam_attr``: ``cond_beam`` with the ``mbr_attr`` risk throughout -- the
  branch set is the top --cond_beam_max_branch alternatives by that risk (the
  most disputed readings of a shared attribute; --cond_beam_branch_mode is
  ignored), and --cond_beam_risk_weight charges it. Gate, argmax slot and
  pruning are cond_beam's.
- ``sem_beam``: HF beam search re-implemented step for step (``--num_beams``,
  ``--length_penalty``): every beam is expanded over the full vocabulary at
  every step, the top 2 x num_beams candidates are kept, EOS candidates in the
  top num_beams finish and are scored on length-normalized log p, and the
  search stops once num_beams have finished. At the default weights it returns
  the same answer as ``beam`` but records its steps during the search.
  The branch set stays HF's; what the semantic quantities steer is the
  *pruning* score,

      S(h o y_t) = S(h) + w_p log p(y_t) +- lambda H(M|C)_t(h) +- rho R_t(y_t),

  with --sem_beam_uncertainty_weight (lambda) pricing the *hypothesis* by the
  attribute-conditional VNE of the slot it stands at -- subtracted under
  --sem_beam_uncertainty_mode evade, added under seek -- and
  --sem_beam_risk_weight (rho) pricing each *token* by its attribute-conditional
  Bayes risk, subtracted under --sem_beam_risk_mode agree (the meaning
  consensus, as ``mbr`` picks greedily) and added under diverse (the disputed
  readings of a shared attribute). --sem_beam_risk_kind chooses Eq. 10, the
  ``mbr_attr`` risk (with the candidate kept in both of its sums unless
  --no-sem_beam_attr_self) or 'joint', 1 - sum_i eta_i K_M[j,i] K_C[j,i].
  --sem_beam_logp_weight (w_p, 1 by default) weighs the likelihood against
  the two; 0 drops it, which needs rho and the topn action
  space and is then beam search with the Bayes risk as the whole objective.
  --sem_beam_action_space topn narrows the ranking to each
  hypothesis's own top-N -- the action space the risk is defined over, so no
  candidate's R_i has to be imputed, at the cost of no longer being HF's beam.
  --sem_beam_rerank_weight is separate again: it re-ranks the finished
  hypotheses on mean H(M|C) and costs nothing.
- ``greedy``, ``sampling``, ``beam``: the decoding baselines. These are HF's
  own decoding, run by ``model.generate`` and kept for the answers they
  produce -- one call, no per-step records. Pass ``--record_risk`` to give one
  a comparable risk trajectory that is measured but never acted on; that adds
  a replay pass over the answer to rebuild the per-step view first.
- ``dola``: DoLa (Chuang et al., ICLR 2024), the fourth baseline and the one
  that is about factuality rather than about likelihood. Greedy over the final
  layer's log-softmax minus an earlier layer's, that layer chosen per step as
  the candidate whose distribution the final one departs from most: what the
  upper blocks add over the lower ones is kept, what both already agreed on
  cancels. ``--dola_layers`` selects the candidates ('low' for the long-answer
  datasets here, 'high' for short-answer QA), ``--dola_repetition_penalty`` is
  the penalty the method comes with. The decoding is the authors' own
  implementation, which ``model.generate`` runs from the ``custom_generate``
  repo ``--dola_custom_generate`` names, so nothing here re-derives it and
  ``--record_risk`` gets it a risk trajectory the same way.
- ``contrastive``: contrastive search (Su et al., NeurIPS 2022), the fifth
  baseline and greedy's degeneration fix. Of the ``--contrastive_top_k`` most
  probable tokens it emits the one maximizing (1 - alpha) p(y) - alpha *
  max_{j<t} cos(h_y, h_j): likelihood traded off against how much a candidate's
  hidden state repeats what the answer has already said, with alpha =
  ``--contrastive_penalty_alpha``. Deterministic, so it is the baseline that
  separates "sampling helps because it is random" from "greedy loops". Also the
  reference implementation, from ``--contrastive_custom_generate``.

``--kernel_masks`` (with ``--kernel_type_gate`` / ``--kernel_name_mask``)
switches the post-hoc token-type masks on for every kernel any of the above
reads, so K_M and K_C are the matrices the masked post-hoc VNE would build from
the same alternatives; see ``decoding.mbr_decoding.kernel_mask_config``.

Every strategy writes ``<exp_name>_<dataset>_<strategy>_generations.pkl`` in the
same record format, so the runs can be compared against each other directly.
"""
import gc
import logging
import os
import random
import torch

import numpy as np
from transformers import set_seed

from decoding.strategies import (COND_BEAM_STRATEGIES, DecodingLLM,
                                 ENCODER_STRATEGIES, SEM_BEAM_STRATEGIES)
from decoding.mbr_decoding import (ATTR_BRANCH_MODE,
                                   CONTRASTIVE_CUSTOM_GENERATE,
                                   DEFAULT_BRANCH_MODE,
                                   DEFAULT_COND_VNE_THRESHOLD,
                                   DEFAULT_CONTRASTIVE_LOW_MEMORY,
                                   DEFAULT_CONTRASTIVE_PENALTY_ALPHA,
                                   DEFAULT_CONTRASTIVE_TOP_K,
                                   DEFAULT_DOLA_LAYERS,
                                   DEFAULT_DOLA_REPETITION_PENALTY,
                                   DEFAULT_ENCODER_PREFIX, DEFAULT_GAMMA,
                                   DEFAULT_KERNEL_PUNCTUATION,
                                   DEFAULT_SEM_BEAM_ACTION_SPACE,
                                   DEFAULT_SEM_BEAM_ENTROPY_THRESHOLD,
                                   DEFAULT_SEM_BEAM_LOGP_WEIGHT,
                                   DEFAULT_SEM_BEAM_ATTR_SELF,
                                   DEFAULT_SEM_BEAM_RISK_KIND,
                                   DEFAULT_SEM_BEAM_RISK_MODE,
                                   DEFAULT_SEM_BEAM_UNCERTAINTY_MODE,
                                   DOLA_CUSTOM_GENERATE, kernel_mask_config,
                                   resolve_contrastive_search,
                                   resolve_dola_layers, resolve_gamma_attribute,
                                   sem_beam_signs)
from models.embedders import load_encoders
from utils.subsequences import generate_words
from utils.utils import get_parser, construct_prompt, save, setup_logger
from utils.data import load_ds

setup_logger()


def main(args):
    """
    Generates LLM answers for a dataset under one decoding strategy and saves
    per-example generation data, mirroring ``generate_answers.main``.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments. Expected fields (same as
        ``generate_answers``):
        - random_seed (int): Seed for dataset sampling and reproducibility.
        - num_samples (int): Number of dataset examples to process.
        - dataset (str): Dataset identifier passed to load_ds.
        - model_id (str): HuggingFace model ID for the LLM.
        - exp_name (str): Experiment name prefix used in output filenames.
        - task_type (str): Task type passed to construct_prompt.
        Additional optional fields:
        - decoding_strategy (str): 'mbr' (default), 'mbr_original',
          'mbr_attr', 'cond_beam', 'cond_beam_attr', 'sem_beam', 'greedy',
          'sampling', 'beam', 'dola' or 'contrastive'.
        - top_n (int): Alternatives per decoding step. Default 10.
        - temperature (float): Applied to logits before the top-N
          re-normalization eta and before sampling. Default 0.1, matching the
          sampling run.
        - top_p (float): Nucleus mass for 'sampling'.
        - num_beams / length_penalty: Beam-search settings.
        - mbr_entropy_threshold (float): Entropy gate of the MBR strategies
          and of 'cond_beam'.
        - mbr_gamma (float or None): RBF bandwidth of the kernels K_M and K_C;
          None selects the cosine kernel.
        - mbr_gamma_attribute (float, 'cos' or None): K_C's own width; None ties
          it to mbr_gamma.
        - cond_beam_vne_threshold (float): H(M | C) above which 'cond_beam'
          branches a hypothesis.
        - cond_beam_distance_threshold (float or None): meaning-distance cutoff
          an alternative must clear to get a beam; None uses the step's mean.
        - cond_beam_max_branch (int or None): successors per beam per step;
          None means num_beams.
        - cond_beam_keep_argmax (bool): give the most probable alternative a
          beam whether or not the branch rule selected it. Default True.
        - cond_beam_branch_mode (str): how the branch set is built --
          'central' (default, the meaning consensus) or 'diverse' (the top
          --cond_beam_max_branch by attribute-conditional dispersion). The gate
          and the pruning score are the same in both.
        - cond_beam_risk_weight (float): lambda in the pruning score
          sum log p - lambda sum R_j. Default 0.0 (log-probability alone).
          The cond_beam_* options apply to 'cond_beam_attr' too, except
          cond_beam_branch_mode.
        - mbr_attr_weighted (bool): 'mbr_attr' / 'cond_beam_attr' -- and
          'sem_beam' under sem_beam_risk_kind 'attr' -- weight the other
          alternatives of their risk by eta (default) or uniformly.
        - sem_beam_uncertainty_weight / sem_beam_uncertainty_mode: lambda and
          its direction ('evade' / 'seek') in sem_beam's pruning score, the
          hypothesis-level H(M | C) term.
        - sem_beam_risk_weight / sem_beam_risk_mode / sem_beam_risk_kind: rho,
          its direction ('agree' / 'diverse') and which risk it charges
          ('cond' = Eq. 10, 'attr' = the mbr_attr risk, 'joint' = one minus
          the expected K_M * K_C similarity) -- the token-level term
          of the same score.
        - sem_beam_attr_self (bool): under sem_beam_risk_kind 'attr', keep the
          candidate itself in both sums of its risk (default), or leave it
          out as mbr_attr does.
          Every sem_beam record's 'beam_stats' carries 'slots': every
          finished hypothesis the answer was picked from, each with its ids,
          text and score split into logp_term / uncertainty_term /
          risk_term, plus the same three per step.
        - sem_beam_logp_weight (float): w_p on the log p term of the pruning
          score; 1.0 (default) keeps it in nats, 0.0 makes the score purely
          semantic (needs sem_beam_risk_weight and action space 'topn').
        - sem_beam_action_space (str): 'vocab' (default, HF's beam) or 'topn'
          (rank only each hypothesis's own top_n alternatives, so every ranked
          candidate has a measured R_i).
        - sem_beam_rerank_weight (float): re-rank the finished hypotheses by
          mean H(M | C); free, and the only knob that acts at lambda = rho = 0.
        - sem_beam_entropy_threshold (float): below it a hypothesis is charged
          nothing and skips the encoders.
        - dola_layers (str): 'dola' -- the earlier layers the final one is
          contrasted against: 'low' (default, the long-answer setting the
          datasets here are), 'high', or a comma-separated list of indices.
        - dola_repetition_penalty (float): 'dola' -- the penalty the method
          comes with (1.2). 1.0 leaves the layer contrast as the only
          difference from 'greedy'.
        - dola_custom_generate (str): 'dola' -- the custom_generate repo the
          reference implementation is run from, or a local clone of it.
        - contrastive_penalty_alpha (float): 'contrastive' -- alpha, the weight
          on the degeneration penalty (0.6). Must be > 0, or generate() runs
          greedy search without saying so.
        - contrastive_top_k (int): 'contrastive' -- k, the candidates the
          penalty ranks (4). Must be > 1, same reason. Unrelated to top_n.
        - contrastive_custom_generate (str): 'contrastive' -- the
          custom_generate repo, or a local clone of it.
        - contrastive_low_memory (bool): 'contrastive' -- expand the k
          candidates one at a time rather than as a batch of k. Same answers,
          less memory, more wall-clock. Default False.
        - record_risk (bool): Measure the attribute-conditional risk along a
          baseline strategy without acting on it.
        - kernel_masks (str or None): function-word mode of the token-type
          kernel masks ('low' / 'equidistant'); None leaves the kernels raw.
        - kernel_type_gate / kernel_name_mask (str or None): the attribute-kernel
          type gate and the name rule, both needing kernel_masks.
        - kernel_punctuation (str): what a punctuation pair gets in both
          kernels, 'low' (default) or 'high' (the post-hoc rule).
        - mbr_encoder_prefix (str): 'sentence' (default) embeds each
          alternative as the post-hoc UQ does -- the question, then the last
          sentence of the answer so far plus the candidate; 'full' embeds the
          whole answer so far plus the candidate, as runs before the flag.
        - max_new_tokens (int): Cap on generated tokens. Default 200.
        - stop_at_newline (bool): Newline tokens act as EOS. Default False.
        - keep_alternatives (bool): Store candidate ids/texts and the
          per-alternative risks R_j per step. Heavy for long runs.
          Default False.
        - emb_model_id / emb_model_id_deltas: see ``models.embedders.load_encoders``.
    """
    experiment_details = {'args': args}
    random.seed(args.random_seed)
    # Ancestral sampling draws from the global torch RNG, so seed it too.
    set_seed(args.random_seed)

    samples = load_ds(args.dataset, seed=args.random_seed,
                      num_samples=args.num_samples)

    logging.info('Dataset loaded!')

    model_id = args.model_id
    exp_name = args.exp_name
    ds_name = args.dataset
    task_type = args.task_type
    strategy = getattr(args, 'decoding_strategy', 'mbr')
    record_risk = bool(getattr(args, 'record_risk', False))
    keep_alternatives = bool(getattr(args, 'keep_alternatives', False))
    llm = DecodingLLM(model_id=model_id)

    logging.info('Model init')

    # sem_beam reads the encoders only when a weight asks it to; at 0.0 it is
    # the plain likelihood beam and needs none.
    sem_lambda = getattr(args, 'sem_beam_uncertainty_weight', 0.0)
    sem_rho = getattr(args, 'sem_beam_risk_weight', 0.0)
    sem_rerank = getattr(args, 'sem_beam_rerank_weight', 0.0)
    sem_u_mode = getattr(args, 'sem_beam_uncertainty_mode',
                         DEFAULT_SEM_BEAM_UNCERTAINTY_MODE)
    sem_r_mode = getattr(args, 'sem_beam_risk_mode', DEFAULT_SEM_BEAM_RISK_MODE)
    sem_r_kind = getattr(args, 'sem_beam_risk_kind', DEFAULT_SEM_BEAM_RISK_KIND)
    sem_attr_self = getattr(args, 'sem_beam_attr_self', DEFAULT_SEM_BEAM_ATTR_SELF)
    sem_space = getattr(args, 'sem_beam_action_space',
                        DEFAULT_SEM_BEAM_ACTION_SPACE)
    sem_w_p = getattr(args, 'sem_beam_logp_weight', DEFAULT_SEM_BEAM_LOGP_WEIGHT)
    sem_entropy = getattr(args, 'sem_beam_entropy_threshold',
                          DEFAULT_SEM_BEAM_ENTROPY_THRESHOLD)
    # Validated before the model loads, so a misspelt mode fails on the command
    # line rather than at the first measured step.
    sem_signs = sem_beam_signs(sem_u_mode, sem_r_mode)
    sem_guided = (strategy in SEM_BEAM_STRATEGIES
                  and bool(sem_lambda or sem_rho or sem_rerank))
    if strategy in SEM_BEAM_STRATEGIES and not sem_w_p:
        # The same two refusals _generate_sem_beam makes, raised here so a
        # sweep fails on the command line rather than after the model loads.
        if not sem_rho:
            raise ValueError('--sem_beam_logp_weight 0 needs a non-zero '
                             '--sem_beam_risk_weight: H(M|C) is the same for '
                             'every continuation of a hypothesis, so on its '
                             'own it cannot rank them.')
        if sem_space != 'topn':
            raise ValueError("--sem_beam_logp_weight 0 needs "
                             "--sem_beam_action_space topn: over the full "
                             'vocabulary every candidate outside the top-N '
                             'carries the same imputed risk.')

    # The baselines only need the encoders when their risk is being measured.
    if strategy in ENCODER_STRATEGIES or record_risk or sem_guided:
        embed_meaning, embed_attribute = load_encoders(args)
    else:
        embed_meaning, embed_attribute = None, None
        logging.info('Strategy %s needs no encoders; skipping them.', strategy)

    # Start answer generation.
    gamma = getattr(args, 'mbr_gamma', DEFAULT_GAMMA)
    gamma_attribute = getattr(args, 'mbr_gamma_attribute', None)
    # --uniform_eta: every semantic measurement below weights a step's
    # alternatives 1/N instead of eta. log p, the entropy gates and the eta
    # tie-breaks are untouched; see the flag's help.
    uniform_eta = bool(getattr(args, 'uniform_eta', False))
    if uniform_eta:
        logging.info('Semantic measurements: uniform weights (1/N per '
                     'alternative), --uniform_eta.')
    # The width K_C actually gets (None = cosine, as for mbr_gamma), resolved
    # before the model loads so a bad value fails first.
    attribute_gamma = resolve_gamma_attribute(gamma, gamma_attribute)
    kernel = 'cosine' if gamma is None else f'rbf(gamma={gamma})'
    if gamma_attribute is not None:
        kernel = (f'K_M {kernel}, K_C '
                  + ('cosine' if attribute_gamma is None else f'rbf(gamma={attribute_gamma})'))
    # Validated up front, so a misspelt mode fails before the model loads its
    # first example rather than at its first open gate.
    kernel_masks = kernel_mask_config(getattr(args, 'kernel_masks', None),
                                      getattr(args, 'kernel_type_gate', None),
                                      getattr(args, 'kernel_name_mask', None),
                                      getattr(args, 'kernel_punctuation',
                                              DEFAULT_KERNEL_PUNCTUATION))
    encoder_prefix = getattr(args, 'mbr_encoder_prefix', DEFAULT_ENCODER_PREFIX)
    attr_weighted = getattr(args, 'mbr_attr_weighted', True)
    # DoLa's settings, resolved here so a misspelt layer selection fails on the
    # command line rather than inside the Hub implementation, which reaches its
    # own check only once the model has loaded and the first prompt is running.
    dola_layers = resolve_dola_layers(getattr(args, 'dola_layers',
                                              DEFAULT_DOLA_LAYERS))
    dola_rep_penalty = float(getattr(args, 'dola_repetition_penalty',
                                     DEFAULT_DOLA_REPETITION_PENALTY))
    dola_source = getattr(args, 'dola_custom_generate', DOLA_CUSTOM_GENERATE)
    # Contrastive search's, for the louder reason: a setting outside
    # generate()'s routing conditions does not raise anywhere, it decodes
    # greedily and writes a file that looks like a contrastive-search run.
    cs_alpha, cs_top_k = resolve_contrastive_search(
        getattr(args, 'contrastive_penalty_alpha',
                DEFAULT_CONTRASTIVE_PENALTY_ALPHA),
        getattr(args, 'contrastive_top_k', DEFAULT_CONTRASTIVE_TOP_K))
    cs_source = getattr(args, 'contrastive_custom_generate',
                        CONTRASTIVE_CUSTOM_GENERATE)
    cs_low_memory = bool(getattr(args, 'contrastive_low_memory',
                                 DEFAULT_CONTRASTIVE_LOW_MEMORY))
    # What the records call the branch set: cond_beam_attr has its own and
    # ignores --cond_beam_branch_mode.
    branch_mode = (ATTR_BRANCH_MODE if strategy == 'cond_beam_attr'
                   else getattr(args, 'cond_beam_branch_mode', DEFAULT_BRANCH_MODE))
    logging.info(80 * '=')
    logging.info('Generating answers (decoding strategy: %s): ', strategy)
    if strategy in SEM_BEAM_STRATEGIES:
        logging.info('Beam search: %d beams, length penalty %s',
                     getattr(args, 'num_beams', 4),
                     getattr(args, 'length_penalty', 1.0))
        if not sem_guided:
            # A w_p of its own changes nothing without a semantic term: scaling
            # every score by a positive constant leaves the ranking, and the
            # length normalization, exactly where they were.
            logging.info('Pruning score: %s (plain likelihood beam)',
                         'sum log p' if sem_w_p == 1.0
                         else f'{sem_w_p} * sum log p, i.e. sum log p')
        else:
            s_h, s_r = sem_signs
            terms = ['sum log p' if sem_w_p == 1.0
                     else ('(no log p)' if not sem_w_p else f'{sem_w_p} * sum log p')]
            if sem_lambda:
                terms.append(f'{"+" if s_h > 0 else "-"} {sem_lambda} * '
                             f'H(M|C) [{sem_u_mode}]')
            if sem_rho:
                kind = (f'{sem_r_kind}{"+self" if sem_attr_self else "-self"}'
                        if sem_r_kind == 'attr' else sem_r_kind)
                terms.append(f'{"+" if s_r > 0 else "-"} {sem_rho} * '
                             f'R_{kind} [{sem_r_mode}]')
            logging.info('Pruning score: %s (measured above top-N entropy %s)',
                         ' '.join(terms), sem_entropy)
            logging.info('Action space: %s',
                         'the full vocabulary (HF beam search)'
                         if sem_space == 'vocab' else
                         f"each hypothesis's top-{getattr(args, 'top_n', 10)} "
                         '(sample-restricted; no imputed R_i)')
            logging.info('Final re-rank: %s',
                         "the search's own order" if not sem_rerank
                         else f'score - {sem_rerank} * mean_t H(M|C)')
    if strategy == 'dola':
        logging.info('DoLa: final layer contrasted against %s, repetition '
                     'penalty %s, implementation from %s',
                     f"the {dola_layers} layers"
                     if isinstance(dola_layers, str)
                     else f'layers {dola_layers}',
                     dola_rep_penalty, dola_source)
    if strategy == 'contrastive':
        logging.info('Contrastive search: alpha %s over the top-%d tokens, '
                     'candidates expanded %s, implementation from %s',
                     cs_alpha, cs_top_k,
                     'one at a time (--contrastive_low_memory)'
                     if cs_low_memory else f'as one batch of {cs_top_k}',
                     cs_source)
    if strategy in ENCODER_STRATEGIES or record_risk or sem_guided:
        logging.info('Bayes-risk kernel: %s', kernel)
        logging.info('Encoder texts: %s',
                     'question + last sentence of prefix + candidate'
                     if encoder_prefix == 'sentence'
                     else 'whole answer so far + candidate')
        logging.info('Token-type kernel masks: %s',
                     'off (raw encoder kernels)' if kernel_masks is None else
                     f"function words '{kernel_masks['function_mode']}', "
                     f"type gate {kernel_masks['type_gate']}, "
                     f"name mask {kernel_masks['name_mask']}, "
                     f"punctuation pairs {kernel_masks['punctuation']}")
    if strategy in ('mbr_attr', 'cond_beam_attr'):
        logging.info('Attribute-aware risk weights: %s',
                     'eta' if attr_weighted else 'uniform')
    if strategy in COND_BEAM_STRATEGIES:
        # The constructions rank on different quantities and in opposite
        # directions, so the cutoff line would be misleading if it read the
        # same for all of them.
        selected = {'central': 'meaning-central',
                    'diverse': 'attribute-conditionally most dispersed',
                    ATTR_BRANCH_MODE: 'largest attribute-aware risk'}[branch_mode]
        cutoff = getattr(args, 'cond_beam_distance_threshold', None)
        if cutoff is None:
            cutoff = 'step mean d_j' if branch_mode == 'central' \
                else 'none (top-N by rank)'
        logging.info('Branch gate: H(M|C) > %s; branch mode: %s (d_j cutoff: '
                     '%s); beams: %d (<= %s successors/step); branch set: %s',
                     getattr(args, 'cond_beam_vne_threshold',
                             DEFAULT_COND_VNE_THRESHOLD),
                     branch_mode, cutoff,
                     getattr(args, 'num_beams', 4),
                     getattr(args, 'cond_beam_max_branch', None) or 'num_beams',
                     f'argmax + {selected}'
                     if getattr(args, 'cond_beam_keep_argmax', True)
                     else f'{selected} only')
        risk_weight = getattr(args, 'cond_beam_risk_weight', 0.0)
        logging.info('Pruning score: %s',
                     'sum log p (likelihood only)' if risk_weight == 0.0
                     else f'sum log p - {risk_weight} * sum R_j')
    logging.info(80 * '=')

    generations = []

    logging.info('top_n=%s max_new_tokens=%s temperature=%s stop_at_newline=%s',
                 getattr(args, 'top_n', 10), getattr(args, 'max_new_tokens', 1024),
                 getattr(args, 'temperature', None), getattr(args, 'stop_at_newline', False))
    it = 0
    for s, example in enumerate(samples):
        if (it + 1) % 10 == 0:
            gc.collect()
            torch.cuda.empty_cache()
        it += 1
        prompt = construct_prompt(example['question'], task_type=task_type)

        generated_text, step_sequences, gen_ids, gen_tokens = llm.generate_with_strategy(
            prompt=prompt,
            strategy=strategy,
            embed_meaning=embed_meaning,
            embed_attribute=embed_attribute,
            top_n=getattr(args, 'top_n', 10),
            temperature=getattr(args, 'temperature', None),
            max_new_tokens=getattr(args, 'max_new_tokens', 1024),
            stop_at_newline=getattr(args, 'stop_at_newline', False),
            keep_alternatives=keep_alternatives,
            top_p=getattr(args, 'top_p', None),
            num_beams=getattr(args, 'num_beams', 4),
            length_penalty=getattr(args, 'length_penalty', 1.0),
            mbr_entropy_threshold=getattr(args, 'mbr_entropy_threshold', 0.6),
            mbr_gamma=getattr(args, 'mbr_gamma', DEFAULT_GAMMA),
            mbr_gamma_attribute=gamma_attribute,
            cond_beam_vne_threshold=getattr(args, 'cond_beam_vne_threshold',
                                            DEFAULT_COND_VNE_THRESHOLD),
            cond_beam_distance_threshold=getattr(
                args, 'cond_beam_distance_threshold', None),
            cond_beam_max_branch=getattr(args, 'cond_beam_max_branch', None),
            cond_beam_keep_argmax=getattr(args, 'cond_beam_keep_argmax', True),
            cond_beam_risk_weight=getattr(args, 'cond_beam_risk_weight', 0.0),
            cond_beam_branch_mode=getattr(args, 'cond_beam_branch_mode',
                                          DEFAULT_BRANCH_MODE),
            record_risk=record_risk,
            uniform_eta=uniform_eta,
            kernel_masks=kernel_masks,
            question=example['question'],
            encoder_prefix=encoder_prefix,
            mbr_attr_weighted=attr_weighted,
            sem_beam_uncertainty_weight=sem_lambda,
            sem_beam_uncertainty_mode=sem_u_mode,
            sem_beam_risk_weight=sem_rho,
            sem_beam_risk_mode=sem_r_mode,
            sem_beam_risk_kind=sem_r_kind,
            sem_beam_attr_self=sem_attr_self,
            sem_beam_action_space=sem_space,
            sem_beam_logp_weight=sem_w_p,
            sem_beam_rerank_weight=sem_rerank,
            sem_beam_entropy_threshold=sem_entropy,
            dola_layers=dola_layers,
            dola_repetition_penalty=dola_rep_penalty,
            dola_custom_generate=dola_source,
            contrastive_penalty_alpha=cs_alpha,
            contrastive_top_k=cs_top_k,
            contrastive_custom_generate=cs_source,
            contrastive_low_memory=cs_low_memory)
        gen_words, gen_ids_words = generate_words(token_ids=gen_ids,
                                                  tokenizer=llm.tokenizer)

        # Per-token uncertainty trajectory of the emitted answer. A baseline
        # strategy run without --record_risk has none, and reporting 0.0 there
        # would read as "certain" instead of "not measured". Steps the entropy
        # gate closed do contribute their 0.0: under Eq. 10 a peaked eta really
        # does put the risk at ~0, since the mass sits on the vanishing
        # self-term.
        risks = [step['risk'] for step in step_sequences
                 if step['risk'] is not None]
        # 'mbr_attr' records +inf at a step where no other alternative shared
        # the emitted token's attribute; the summaries skip those, the list keeps them.
        finite_risks = [r for r in risks if np.isfinite(r)]

        # How much the search actually branched, over every hypothesis and not
        # only the one that won. LLM._generate_cond_beam leaves it here; the
        # other strategies never set it.
        beam_stats = (getattr(llm, 'last_cond_beam_stats', None)
                      if strategy in COND_BEAM_STRATEGIES else
                      getattr(llm, 'last_sem_beam_stats', None)
                      if strategy in SEM_BEAM_STRATEGIES else None)

        generations.append({
            'example': example,
            'topic': example.get('topic', None),
            'decoding_strategy': strategy,
            # The output filename carries the strategy but not the kernel or the
            # branch gate, so a sweep over either is only tellable apart from
            # inside the records.
            'mbr_gamma': getattr(args, 'mbr_gamma', DEFAULT_GAMMA),
            # The attribute kernel's effective width, read like mbr_gamma (None =
            # cosine) and equal to it when --mbr_gamma_attribute was unset. Files
            # from before the flag have no key; their K_C is mbr_gamma's.
            'mbr_gamma_attribute': attribute_gamma,
            'cond_beam_vne_threshold': getattr(args, 'cond_beam_vne_threshold',
                                               DEFAULT_COND_VNE_THRESHOLD),
            'cond_beam_distance_threshold': getattr(
                args, 'cond_beam_distance_threshold', None),
            'cond_beam_keep_argmax': getattr(args, 'cond_beam_keep_argmax', True),
            # The branch set actually used: 'attr' under cond_beam_attr.
            'cond_beam_branch_mode': branch_mode,
            'cond_beam_risk_weight': getattr(args, 'cond_beam_risk_weight', 0.0),
            # None when the kernels were raw; the filename does not say. A dict
            # without 'punctuation' predates the option and used 'high'.
            'kernel_masks': kernel_masks,
            # What the encoders embedded. Files from before the flag have no
            # key; those embedded the whole answer so far ('full').
            'mbr_encoder_prefix': encoder_prefix,
            # How mbr_attr / cond_beam_attr weighted their risk (eta if True).
            # Files from before the flag have no key.
            'mbr_attr_weighted': attr_weighted,
            # Whether every semantic measurement weighted the alternatives 1/N
            # instead of eta (--uniform_eta). Files from before the flag have
            # no key; those were eta-weighted.
            'uniform_eta': uniform_eta,
            # Beam settings, which the filename does not carry either. Files
            # from before these keys have to be read off the run's args.
            'num_beams': getattr(args, 'num_beams', 4),
            'length_penalty': getattr(args, 'length_penalty', 1.0),
            # sem_beam's pruning score; every weight 0.0 is the plain beam.
            # Files from before the modes existed are 'evade' runs with no risk
            # term (the only score there was).
            'sem_beam_uncertainty_weight': sem_lambda,
            'sem_beam_uncertainty_mode': sem_u_mode,
            'sem_beam_risk_weight': sem_rho,
            'sem_beam_risk_mode': sem_r_mode,
            'sem_beam_risk_kind': sem_r_kind if sem_rho else None,
            # Whether the 'attr' risk kept the candidate in both of its sums.
            # A sem_beam 'attr' file without the key left it out.
            'sem_beam_attr_self': (sem_attr_self
                                   if sem_rho and sem_r_kind == 'attr' else None),
            'sem_beam_action_space': sem_space,
            'sem_beam_logp_weight': sem_w_p,
            'sem_beam_rerank_weight': sem_rerank,
            'sem_beam_entropy_threshold': sem_entropy if sem_guided else None,
            # DoLa's settings, which the filename does not carry either. Files
            # from before the strategy existed have no key.
            'dola_layers': dola_layers if strategy == 'dola' else None,
            'dola_repetition_penalty': (dola_rep_penalty if strategy == 'dola'
                                        else None),
            'dola_custom_generate': dola_source if strategy == 'dola' else None,
            # Contrastive search's, likewise absent from the filename.
            'contrastive_penalty_alpha': (cs_alpha if strategy == 'contrastive'
                                          else None),
            'contrastive_top_k': (cs_top_k if strategy == 'contrastive'
                                  else None),
            'contrastive_custom_generate': (cs_source if strategy == 'contrastive'
                                            else None),
            # A cost setting, not a decoding one: two runs differing only in
            # this should hold identical answers, which is worth being able to
            # check from the files.
            'contrastive_low_memory': (cs_low_memory if strategy == 'contrastive'
                                       else None),
            'generated_text': generated_text,
            'step_sequences': step_sequences,
            'gen_ids': gen_ids,
            'gen_tokens': gen_tokens,
            'gen_ids_words': gen_ids_words,
            'gen_words': gen_words,
            'risks': risks,
            'mean_risk': float(np.mean(finite_risks)) if finite_risks else None,
            'max_risk': float(np.max(finite_risks)) if finite_risks else None,
            'beam_stats': beam_stats}
        )
        if (beam_stats is not None and it % 5 == 0
                and strategy in SEM_BEAM_STRATEGIES):
            # Whether the re-rank ever moved the pick is only visible here: the
            # records are the winner's path, so they cannot say what it beat.
            winner = (beam_stats['slots'][beam_stats['chosen_slot']]
                      if beam_stats['slots'] else None)
            logging.info('ex %d | %d steps, measured at %.1f%% of '
                         'hypothesis-steps, winner slot %d of %d finished '
                         '| mean H(M|C) %.4f, mean R %.4f', it,
                         beam_stats['n_steps'],
                         100 * beam_stats['n_measured']
                         / max(beam_stats['n_hypothesis_steps'], 1),
                         beam_stats['chosen_slot'], len(beam_stats['slots']),
                         winner['mean_cond_vne'] if winner else float('nan'),
                         winner['mean_bayes_risk'] if winner else float('nan'))
            if winner is not None:
                # What the winner beat, term by term. The records hold the
                # winner's path only, so this is the one place the run says how
                # close the decision was and which term decided it.
                spread = lambda key: (
                    max(c[key] for c in beam_stats['slots'])
                    - min(c[key] for c in beam_stats['slots']))
                logging.info('        winner terms: log p %.3f, H %.3f, R %.3f'
                             ' -> %.3f (spread over %d options: log p %.3f, '
                             'H %.3f, R %.3f)',
                             winner['logp_term'], winner['uncertainty_term'],
                             winner['risk_term'], winner['score'],
                             len(beam_stats['slots']), spread('logp_term'),
                             spread('uncertainty_term'), spread('risk_term'))
        elif (beam_stats is not None and it % 5 == 0
                and strategy in COND_BEAM_STRATEGIES):
            logging.info('ex %d | gate open %.1f%% of measured steps, beam '
                         'expanded %.1f%% of hypothesis-steps, mean width %.2f, '
                         'H(M|C) median %.4f (threshold %s)',
                         it, 100 * beam_stats['gate_open_rate'],
                         100 * beam_stats['expansion_rate'],
                         beam_stats['mean_beam_width'],
                         (beam_stats['cond_vne_quantiles'] or {}).get(0.5, float('nan')),
                         beam_stats['vne_threshold'])

    save(generations, f'{exp_name}_{ds_name}_{strategy}_generations.pkl')
    save(experiment_details, f'{exp_name}_{ds_name}_{strategy}_experiment_details.pkl')
    logging.info('Run complete.')
    del llm


if __name__ == '__main__':
    parser = get_parser()
    args, unknown = parser.parse_known_args()
    logging.info('Starting new run with args: %s', args)

    if unknown:
        raise ValueError(f'Unkown args: {unknown}')

    logging.info('STARTING `decode_answers`!')
    main(args)
    logging.info('FINISHED `decode_answers`!')