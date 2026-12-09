"""Pickle I/O, logging, the shared command-line parser and the prompt template."""
import pickle
import logging
import argparse

# decoding.mbr_decoding owns the decoding defaults and imports nothing from
# utils.utils, so the flags can default to them without a cycle.
from decoding.mbr_decoding import (BRANCH_MODES, CONTRASTIVE_CUSTOM_GENERATE,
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
                                   DOLA_CUSTOM_GENERATE, DOLA_LAYER_MODES,
                                   ENCODER_PREFIXES, KERNEL_MASK_MODES,
                                   KERNEL_PUNCTUATION_MODES,
                                   SEM_BEAM_ACTION_SPACES, SEM_BEAM_RISK_KINDS,
                                   SEM_BEAM_RISK_MODES,
                                   SEM_BEAM_UNCERTAINTY_MODES)
from uncertainty.metric_specs import DEFAULT_GAMMAS
from uncertainty.vne import NAME_MASKS, TYPE_GATES
# Likewise for the stored-alternatives default; utils.step_logits imports only torch.
from utils.step_logits import DEFAULT_TOP_K

def save(file, name):
    with open(name, 'wb') as f:
        pickle.dump(file, f)

def load(name):
    with open(name, 'rb') as file:
        a = pickle.load(file)
    return a

def setup_logger():
    """Setup logger to always print time and level."""
    logging.basicConfig(
        format='%(asctime)s %(levelname)-8s %(message)s',
        level=logging.INFO,
        datefmt='%Y-%m-%d %H:%M:%S')
    logging.getLogger().setLevel(logging.INFO)


def ensure_nltk_data():
    """Fetch the NLTK resources the pipeline reads if they are not on disk.

    ``punkt_tab`` (or the older ``punkt``) splits the alternatives into sentences;
    ``stopwords`` is half of the function-word reference set (utils.token_types).
    """
    import nltk
    for paths, package in ((('tokenizers/punkt_tab', 'tokenizers/punkt'), 'punkt_tab'),
                           (('corpora/stopwords',), 'stopwords')):
        if any(_nltk_has(path) for path in paths):
            continue
        nltk.download(package, quiet=True)


def _nltk_has(path):
    import nltk
    try:
        nltk.data.find(path)
        return True
    except LookupError:
        return False


def get_parser():
    """The command-line parser shared by the three scripts.

    Every script reads the options it needs and ignores the rest, so one run's
    settings can be handed to the next stage unchanged.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--random_seed', type=int, default=10)

    # --- models --------------------------------------------------------------------
    parser.add_argument(
        "--model_id", type=str, default="mistralai/Mistral-7B-Instruct-v0.3",
        help="HuggingFace id of the generating LLM. compute_uncertainty.py uses its "
             "tokenizer to rebuild the alternatives, so it must be the model that "
             "produced the generations.")
    parser.add_argument(
        "--emb_model_id", type=str, default="all-MiniLM-L6-v2",
        help="SentenceTransformer id or directory of the meaning encoder.")
    parser.add_argument(
        "--emb_model_id_deltas", type=str, default="all-MiniLM-L6-v2",
        help="SentenceTransformer id or directory of the attribute encoder. The same id as "
             "--emb_model_id loads one model for both roles.")
    parser.add_argument(
        "--ellm_model_id", type=str, default="MoritzLaurer/DeBERTa-v3-base-mnli",
        help="NLI model behind semantic entropy and the NLI baselines CCP / Semantic Density / "
             "KLE (compute_uncertainty.py): any sequence-classification checkpoint with "
             "entailment / neutral / contradiction labels, hub id or directory.")

    # --- data and run naming -------------------------------------------------------
    parser.add_argument(
        "--dataset", type=str, default="trivia_qa",
        choices=['trivia_qa', 'trivia_qa_data', 'factscore_bio', 'longfact_objects', 'longfact_concepts'],
        help="Dataset to use (utils.data.load_ds).")
    parser.add_argument(
        "--exp_name", type=str, help="Experiment name used for saving; every file is "
                                     "<exp_name>_<dataset>_<...>.pkl, so a directory prefix moves them.")
    parser.add_argument(
        "--num_samples", type=int, default=5,
        help="Number of prompts to sample from the dataset (generation scripts).")
    parser.add_argument(
        "--task_type", default='qa', type=str, choices=['qa', 'bio'],
        help="'qa': short-answer prompt, and the encoders embed the whole decoded answer; "
             "'bio': long-form prompt, and the encoders embed the last sentence of each "
             "alternative.")

    # --- post-hoc uncertainty (compute_uncertainty.py) -----------------------------
    parser.add_argument(
        "--n", type=int, default=10,
        help="Alternatives per generation step (top-n of the stored logits).")
    parser.add_argument(
        "--emb_batch_size", type=int, default=256,
        help="Batch size for the sentence-transformer encoders. All alternatives of "
             "a generation are embedded in one pass; raise this to fill a larger GPU.")
    parser.add_argument(
        "--emb_fp16", action="store_true",
        help="Run the sentence-transformer encoders in half precision on CUDA (~2x faster): fp16, "
             "except Gemma encoders, which overflow to NaN in fp16 and are run in bf16 instead.")
    parser.add_argument(
        "--nli_batch_size", type=int, default=64,
        help="Batch size for the NLI entailment model when deriving semantic clusters.")
    parser.add_argument(
        "--nli_fp16", action="store_true",
        help="Run the NLI entailment model in fp16 on CUDA (~2x faster).")
    parser.add_argument(
        "--vne_grid_gammas", type=str, default=DEFAULT_GAMMAS,
        help="Comma-separated kernels of the VNE grid, one config set per entry: 'cos' "
             "for the cosine kernel or an RBF gamma. Per entry the run scores the plain "
             "config, the cross-type gate on the attribute kernel, the name / title rule, "
             "and both.")
    parser.add_argument(
        "--vne_grid_attribute_gammas", type=str, default=None,
        help="Comma-separated kernels for the attribute side of the VNE grid ('cos' or an RBF "
             "gamma), giving the attribute kernel its own width: the configs run over every "
             "(--vne_grid_gammas meaning kernel, attribute kernel) pair, stored with a "
             "'gamma_attribute' spec key (stage part 'attribute-rbf<g>') unless the two are equal. "
             "Include the meaning gammas here to keep the tied configs. Default: unset, the "
             "attribute kernel uses the meaning gamma.")
    parser.add_argument(
        "--vne_grid_targeted", nargs='+', choices=['low', 'equidistant', 'none'], default=None,
        help="Function-word treatment(s) of the plain VNE configs: 'low' (function-word "
             "alternatives pushed away from everything, each other included), "
             "'equidistant', or 'none' (no token-type mask); the gated / name-masked "
             "variants always run in 'low'. Several modes (e.g. 'none low') give one plain "
             "config per mode. Default: the --function_masking mode(s) when that is given, "
             "else 'low'. Note --vne_skip_function_embeddings needs every config targeted.")
    parser.add_argument(
        "--function_masking", nargs='+', default=None, choices=['none', 'low'],
        help="One function-word treatment for every estimator of the run. 'low' gives the "
             "baselines the mask the targeted VNE configs apply inside their kernel -- a "
             "function-word alternative is a point of its own, apart from everything -- each "
             "through the relation it reads (uncertainty.function_masking): SE, its own "
             "class on both levels; CCP, neutral, out of both sums; Semantic Density / KLE, "
             "kernel 0; TokenSAR, a generated function word's relevance is the kernel's low, "
             "so it scores ~0. The negative log-probability and the token entropy are left "
             "alone. 'none' leaves the baselines as published. The VNE grid follows the flag "
             "unless --vne_grid_targeted is given, and so do the --emb_baselines kernels "
             "unless --emb_baseline_targeted is. Several modes ('none low') score every "
             "baseline under each in one run: the first fills the usual record keys, the "
             "others are stored as {mode: {baseline: scores}} under 'function_masked' and SE "
             "as an 'se_targeted-<mode>' metrics_results entry. Unset: the baselines as "
             "published and the VNE grid in 'low'. A masked run tags its output file "
             "'_fw-<mode>' ('_fw-none-low' for several), so the unmasked run is kept; the "
             "NLI relations are cached unmasked, so --reuse_nli_clusters works across modes.")
    parser.add_argument(
        "--use_uniform", action="store_true",
        help="Weight every alternative of a step uniformly (1/n) inside the VNE "
             "estimators instead of by its generation probability. Only the VNE "
             "configs are affected -- SE and the baselines keep the real "
             "probabilities -- and the output file gets a '_uniform' suffix so a "
             "probability-weighted run is not overwritten.")
    parser.add_argument(
        "--vne_skip_function_embeddings", action="store_true",
        help="Force the embedding pass to skip function-word alternatives. A targeted "
             "('low'/'equidistant') VNE config fills their kernel rows from the "
             "masking rule alone, so it never reads those embeddings -- dropping them "
             "cuts ~22%% of the encoder work. This happens automatically when every "
             "VNE config in the run is targeted; the flag makes it an error instead of "
             "a silent full encode when some config would need the rows.")
    parser.add_argument(
        "--se_cluster_mode", type=str, default='all_pairs',
        choices=['all_pairs', 'representatives'],
        help="How SE turns NLI relations into semantic classes. 'all_pairs' (default) "
             "is the construction this project's results were produced with; "
             "'representatives' follows the official SemanticClassesCalculator "
             "(cheaper and provably nested).")
    parser.add_argument(
        "--se_transitive_closure", action="store_true",
        help="Propagate entailment/contradiction chains through each step's relation "
             "matrix before clustering (se_cluster_mode='all_pairs' only); makes the "
             "partition coarser.")
    # --- baselines (compute_uncertainty.py) ----------------------------------------
    parser.add_argument(
        "--baselines", nargs='+', default=None,
        choices=['all', 'none', 'ccp', 'semantic_density', 'kle', 'token_sar'],
        help="Published estimators to score next to SE and the VNE grid, adapted to the "
             "generation step: Claim-Conditioned Probability, Semantic Density and Kernel "
             "Language Entropy read the NLI model's relations between the step's "
             "alternatives (--ellm_model_id, the model SE uses, so any NLI checkpoint can "
             "be put behind them); TokenSAR reads a similarity model (--token_sar_model). "
             "Stored under the record keys 'ccp', 'semantic_density', 'kle', 'token_sar'. "
             "'all' = the four. Default: none.")
    parser.add_argument(
        "--ccp_nli_context", type=str, default='no_context',
        choices=['no_context', 'fact_pref'],
        help="Texts CCP compares by NLI. 'no_context' (default) is the bare "
             "punctuation-stripped candidate tokens, the official default. 'fact_pref' "
             "uses the question-prefixed sentence SE and VNE see; the official fact_pref "
             "prefixes each candidate with its attribute's tokens, which do not exist at "
             "scoring time, so that mode is an adaptation rather than a port.")
    parser.add_argument(
        "--ccp_stopwords", type=str, default='vne',
        choices=['vne', 'nltk', 'reference', 'normalized'],
        help="Which steps CCP skips as function words (CCP = 1 there, no NLI). 'vne' "
             "(default) is the VNE kernel masking's own rule at the generated token (the "
             "step's function-word mask, utils.token_types.build_token_type_masks), so CCP "
             "and the VNE configs agree on what a function word is. 'nltk' is the official "
             "predicate: the raw token against NLTK's lowercase list. 'reference' matches "
             "the shared function-word set by string; 'normalized' strips punctuation and "
             "case first and also skips punctuation tokens.")
    parser.add_argument(
        "--semantic_density_weighting", type=str, default='token',
        choices=['token', 'sequence'],
        help="Weight w_i Semantic Density gives an alternative. 'token' (default) is "
             "the alternative token's probability -- the step-level analogue of the "
             "reference's sample probability, since alternatives of a step differ in "
             "exactly that token. 'sequence' is the literal port, "
             "P(prefix + alternative) ** (1/len), whose shared prefix factor flattens "
             "the weights towards uniform as the generation gets longer.")
    parser.add_argument(
        "--kle_t", type=float, default=0.3,
        help="Heat-kernel temperature of Kernel Language Entropy (the paper's value).")
    parser.add_argument(
        "--kle_symmetrize", type=str, default='both_directions',
        choices=['both_directions', 'mirror'],
        help="How KLE builds its semantic graph. 'both_directions' (default) is the "
             "reference: score (i,j) and (j,i) and sum them. 'mirror' scores i<j only "
             "and mirrors it -- every KLE pair is then one SE has scored, at the price of "
             "ignoring that entailment is directional.")
    parser.add_argument(
        "--token_sar_model", type=str, default='cross-encoder/stsb-roberta-large',
        help="Similarity model behind the TokenSAR relevance term (default: the STS "
             "cross-encoder used in the SAR paper). With --token_sar_model_type bi-encoder "
             "any SentenceTransformer id or directory, e.g. the --emb_model_id of the run.")
    parser.add_argument(
        "--token_sar_model_type", type=str, default='cross-encoder',
        choices=['cross-encoder', 'bi-encoder'],
        help="How --token_sar_model scores a pair: 'cross-encoder' (paper) or "
             "'bi-encoder' cosine similarity with a SentenceTransformer.")
    parser.add_argument(
        "--token_sar_batch_size", type=int, default=32,
        help="Batch size for the TokenSAR similarity model.")
    parser.add_argument(
        "--emb_baselines", nargs='+', default=None,
        choices=['all', 'none', 'kle', 'semantic_density', 'ccp'],
        help="Score CCP / Semantic Density / KLE from the run's sentence encoders instead "
             "of the NLI model (uncertainty.embedding_baselines), so the baselines read "
             "the models the VNE configs read. KLE and Semantic Density take the step's "
             "meaning kernel under each of the run's VNE meaning kernels (W = 2K for the "
             "semantic graph; k_i = K[chosen, i]); CCP thresholds that kernel for 'same "
             "meaning' and the attribute encoder's kernel for 'same attribute', the two cuts "
             "chosen on --emb_baseline_calibration. Stored under the record's "
             "'embedding_baselines' (kle_rbf5_targeted-low_embedding, ...). "
             "'all' = kle semantic_density ccp. Default: off.")
    parser.add_argument(
        "--emb_baseline_gammas", type=str, default=None,
        help="Comma-separated meaning kernels for --emb_baselines ('cos' or an RBF gamma), one "
             "score set per entry. Default: the distinct meaning kernels of the run's VNE "
             "configs (--vne_grid_gammas), so the baselines see exactly the VNE kernels.")
    parser.add_argument(
        "--emb_baseline_targeted", choices=['low', 'equidistant', 'none'], default=None,
        help="Function-word treatment of the --emb_baselines kernels, applied as the "
             "targeted VNE configs apply it; 'none' is the raw kernel, which needs every "
             "alternative encoded. Default: the --function_masking mode(s) when that is "
             "given, else the --vne_grid_targeted of the run.")
    parser.add_argument(
        "--emb_baseline_attribute_gamma", type=str, default='cos',
        help="--emb_baselines ccp: the kernel over the attribute encoder's embeddings that "
             "decides 'same attribute' ('cos' or an RBF gamma). Default: cosine.")
    parser.add_argument(
        "--emb_baseline_attribute_grid", type=str, default='scalar', choices=['scalar', 'band'],
        help="--emb_baselines ccp: shape of the attribute cut's candidates on the calibration "
             "pairs. 'scalar' (default): same attribute above the within-attribute mean + k*std. "
             "'band': same attribute unless the similarity falls strictly between the "
             "contradiction and the entailment mean, each end moved outwards by k*std; for "
             "an encoder that was not trained to separate attributes.")
    parser.add_argument(
        "--emb_baseline_attribute_threshold", type=str, default=None,
        help="--emb_baselines ccp: pin the attribute cut instead of choosing it on the "
             "calibration pairs: one value, or 'lower,upper' for a band (same attribute unless "
             "the similarity falls strictly inside). In the attribute kernel's currency.")
    parser.add_argument(
        "--emb_baseline_meaning_threshold", type=float, default=None,
        help="--emb_baselines ccp: pin the meaning cut for every meaning kernel instead of "
             "choosing it on the calibration pairs (pass it only with one kernel unless "
             "they share a scale).")
    parser.add_argument(
        "--emb_baseline_calibration", type=str,
        default='finetuning/data/holistic/test.jsonl',
        help="--emb_baselines ccp: the pair file (JSON lines with sentence1 / sentence2 / "
             "score in -1, 0, 1) the two thresholds are chosen on. Default: the finetuning "
             "test split.")

    parser.add_argument(
        "--reuse_nli_clusters", action="store_true",
        help="Load previously derived NLI clusters, and the NLI baselines' relations, from "
             "--nli_clusters_path instead of running the entailment model again. Relations "
             "the cache lacks (or holds under other --ccp_* / --kle_symmetrize settings) "
             "are derived and added to it.")
    parser.add_argument(
        "--nli_clusters_path", type=str, default=None,
        help="Path of the NLI cluster cache (default: <exp_name>_<dataset>_nli_clusters.pkl).")
    parser.add_argument(
        "--timings_path", type=str, default=None,
        help="Where to write per-stage timing records "
             "(default: <exp_name>_<dataset>_timings.csv).")
    parser.add_argument(
        "--no_timing", action="store_true",
        help="Disable stage timing instrumentation.")
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process only the first N generations (debugging). Default: all of them.")

    # --- generation (generate_answers.py / decode_answers.py) ----------------------
    parser.add_argument(
        "--temperature", type=float, default=1.0,
        help="Sampling temperature of decode_answers.py: applied to the logits before "
             "the top-N re-normalisation eta and before sampling.")
    parser.add_argument(
        "--stop_at_newline", action="store_true",
        help="Treat every newline-containing token as an additional EOS during "
             "generation, so a short-answer generation ends with its line.")
    parser.add_argument(
        "--store_top_k", type=int, default=DEFAULT_TOP_K,
        help="Alternatives kept per generation step by generate_answers.py: each "
             "step stores its top-K logits plus the full-vocabulary logsumexp instead "
             "of the whole (vocab,) vector. Must be at least the largest --n any "
             "later compute_uncertainty.py run will ask for.")
    parser.add_argument("--max_new_tokens", type=int, default=1024,
                        help="Cap on generated tokens (decode_answers.py).")
    parser.add_argument(
        "--keep_alternatives", action="store_true",
        help="decode_answers.py: store each step's candidate ids / texts and the "
             "per-alternative risks in the records. Heavy for long runs.")

    _add_decoding_args(parser)
    return parser


# --- Decoding strategies (decode_answers.py) ---
def _optional_float(value):
    """argparse type for a float knob whose 'off' setting is None.

    ``--vne_gamma`` can default to None because its *on* setting is the float;
    the MBR kernels default to RBF, so the cosine fallback needs a spelling on
    the command line.
    """
    return None if str(value).strip().lower() in ('none', 'null', '') else float(value)


def _attribute_gamma(value):
    """argparse type for ``--mbr_gamma_attribute``: 'cos' for the cosine kernel, else an RBF width.

    Unlike ``--mbr_gamma``, None is not free to mean cosine here -- an unset flag
    (None) ties the attribute kernel to ``--mbr_gamma`` -- so 'cos' / 'cosine' / 'none'
    all spell the cosine kernel as the string 'cos', the post-hoc ``gamma_attribute``
    convention (``models.mbr_decoding.resolve_gamma_attribute``).
    """
    text = str(value).strip().lower()
    if text in ('cos', 'cosine', 'none'):
        return 'cos'
    try:
        gamma = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected 'cos' or a positive number, got {value!r}") from None
    if not gamma > 0:
        raise argparse.ArgumentTypeError(
            f"expected 'cos' or a positive number, got {value!r}")
    return gamma


def _optional_str(value):
    """argparse type for a string knob whose 'off' setting is None ('none')."""
    return None if str(value).strip().lower() in ('none', 'null', '') else str(value)


def _add_decoding_args(parser):
    decoding = parser.add_argument_group(
        'decoding strategy',
        'How `decode_answers.py` picks each token. Only --decoding_strategy '
        'changes the rule; the remaining options configure one strategy each.')
    decoding.add_argument(
        "--decoding_strategy", type=str, default='mbr',
        choices=['mbr', 'mbr_original', 'mbr_attr', 'cond_beam',
                 'cond_beam_attr', 'sem_beam', 'greedy', 'sampling', 'beam',
                 'dola', 'contrastive'],
        help="'mbr' (default) is attribute-conditional Bayes-optimal decoding; "
             "'mbr_original' is the unconditional MBR baseline that emits the "
             "candidate closest to the mean meaning embedding (no attribute space); "
             "'mbr_attr' is attribute-aware MBR, the 'mbr' risk divided by the "
             "attribute mass it was taken over: R_j = sum_{i != j} w_i K_C[j,i] "
             "(1 - K_M[j,i]) / sum_{i != j} w_i K_C[j,i], w = eta or uniform "
             "(--no-mbr_attr_weighted), +inf where no other alternative shares "
             "the attribute; "
             "'cond_beam' is beam search that only branches where the "
             "attribute-conditional VNE says the meaning is unsettled "
             "(--cond_beam_vne_threshold) and only into the alternatives "
             "--cond_beam_branch_mode picks -- the meaning-central ones or the "
             "attribute-conditionally most dispersed ones; "
             "'cond_beam_attr' is the same beam branching into the top "
             "--cond_beam_max_branch alternatives by the 'mbr_attr' risk (the "
             "most disputed readings of a shared attribute), with that risk also "
             "in the --cond_beam_risk_weight penalty; "
             "'sem_beam' is HF beam search (--num_beams, --length_penalty) "
             "re-implemented step for step -- every beam expanded over the "
             "full vocabulary at every step, so at the default weights the "
             "same answer as 'beam' -- with its steps recorded during the "
             "search and the semantic terms on its *pruning* score rather than "
             "on the branch set: --sem_beam_uncertainty_weight / _mode prices "
             "a hypothesis by the H(M|C) of the slot it stands at (evade / "
             "seek) and --sem_beam_risk_weight / _mode prices each token by "
             "its Bayes risk (agree / diverse); "
             "'greedy', 'sampling' (temperature + --top_p nucleus), 'beam' "
             "(--num_beams), 'dola' and 'contrastive' are the decoding "
             "baselines. 'dola' is DoLa (Chuang et al., ICLR 2024): greedy "
             "over the final layer's log-softmax minus an earlier layer's, "
             "the earlier layer picked per step by Jensen-Shannon divergence "
             "from the final one, run by the authors' own implementation "
             "(--dola_layers, --dola_repetition_penalty, "
             "--dola_custom_generate). 'contrastive' is contrastive search "
             "(Su et al., NeurIPS 2022): of the --contrastive_top_k most "
             "probable tokens, the one maximizing (1 - alpha) p(y) - alpha * "
             "max_{j<t} cos(h_y, h_j), likelihood against how much the "
             "candidate's hidden state repeats the answer so far -- greedy's "
             "degeneration fix, and deterministic (--contrastive_penalty_alpha, "
             "--contrastive_custom_generate). Each writes its own "
             "<exp_name>_<dataset>_<strategy>_generations.pkl.")
    decoding.add_argument(
        "--top_p", type=float, default=0.9,
        help="Nucleus threshold of the sampling distribution. Used by "
             "--decoding_strategy sampling.")
    decoding.add_argument(
        "--top_n", type=int, default=10,
        help="Alternatives per decoding step entering the kernels (the live top-N "
             "view of mbr, mbr_attr, cond_beam, cond_beam_attr and sem_beam).")
    decoding.add_argument(
        "--num_beams", type=int, default=4,
        help="Beams for --decoding_strategy beam, cond_beam and sem_beam.")
    decoding.add_argument(
        "--length_penalty", type=float, default=1.0,
        help="Beam-search length penalty (>1 favours longer answers).")
    decoding.add_argument(
        "--mbr_entropy_threshold", type=float, default=0.8,
        help="Steps at or below this normalized entropy skip the encoders and emit "
             "the argmax, since a near-deterministic belief has nothing for the MBR "
             "rule to arbitrate. Applies to both MBR strategies and to cond_beam, "
             "where such a step also cannot open the branch gate.")
    decoding.add_argument(
        "--mbr_gamma", type=_optional_float, default=DEFAULT_GAMMA,
        help=f"RBF bandwidth of the kernels K_M and K_C the Bayes risk is built "
             f"from (default {DEFAULT_GAMMA}). Pass 'none' to fall back on the "
             f"cosine kernel, as gamma=None does post-hoc. Applies to "
             f"both MBR strategies and to --record_risk.")
    decoding.add_argument(
        "--mbr_gamma_attribute", type=_attribute_gamma, default=None,
        help="Width of the attribute kernel K_C alone, wherever K_C is read: the "
             "risk of 'mbr' / 'mbr_attr' and --record_risk, and the H(M|C) "
             "gate, branch set and risk penalty of cond_beam / cond_beam_attr. 'cos' selects the cosine "
             "kernel, a positive number an RBF of that width. Unset (default), "
             "K_C shares --mbr_gamma. 'mbr_original' has no attribute kernel.")
    decoding.add_argument(
        "--mbr_encoder_prefix", type=str, default=DEFAULT_ENCODER_PREFIX,
        choices=list(ENCODER_PREFIXES),
        help="What the meaning and attribute encoders embed per alternative, for "
             "mbr, mbr_original, mbr_attr, cond_beam, cond_beam_attr and "
             "--record_risk. 'sentence' "
             f"(default {DEFAULT_ENCODER_PREFIX!r}) is the post-hoc UQ view: the "
             "question, then the last sentence of the answer so far plus the "
             "candidate. 'full' embeds the whole answer so far plus the "
             "candidate, without the question -- every run before this flag. "
             "Not in the output filename; records carry it as mbr_encoder_prefix.")
    decoding.add_argument(
        "--mbr_attr_weighted", action=argparse.BooleanOptionalAction,
        default=True,
        help="--decoding_strategy mbr_attr / cond_beam_attr, and sem_beam "
             "under --sem_beam_risk_kind attr: weight the "
             "other alternatives of the attribute-aware risk by their top-N "
             "probability eta (default). Pass --no-mbr_attr_weighted to weight "
             "them uniformly; ties are still broken toward the likelier token. "
             "Not in the output filename; records carry it as mbr_attr_weighted.")
    decoding.add_argument(
        "--cond_beam_vne_threshold", type=float, default=DEFAULT_COND_VNE_THRESHOLD,
        help=f"--decoding_strategy cond_beam / cond_beam_attr: branch a beam at "
             f"a step whose attribute-conditional VNE H(M|C) over the top-N alternatives exceeds "
             f"this (default {DEFAULT_COND_VNE_THRESHOLD}). H(M|C) is normalized "
             f"by log N, so the number means the same at any --top_n, but what "
             f"counts as high depends on the encoders -- sweep it. Below the "
             f"threshold the step emits the argmax and the beam does not widen.")
    decoding.add_argument(
        "--cond_beam_distance_threshold", type=_optional_float, default=None,
        help="--decoding_strategy cond_beam / cond_beam_attr: an alternative "
             "gets a beam of its own only if its total meaning distance d_j = sum_{i != j} "
             "(1 - K_M[j,i]) is at or below this; the most probable alternative "
             "always gets one, so branching adds to the greedy continuation rather "
             "than replacing it. Default 'none' uses each step's own mean d_j, i.e. "
             "branch into the alternatives that are more meaning-central than "
             "average; an absolute number is exact but does not survive a change of "
             "--top_n, --mbr_gamma or encoder, since d_j sums over top_n - 1 terms. "
             "Under --cond_beam_branch_mode diverse the selection runs the other "
             "way round: d_j is the attribute-conditional dispersion, this is a floor "
             "rather than a ceiling, and 'none' means no cutoff at all -- the "
             "top --cond_beam_max_branch are taken by rank. cond_beam_attr "
             "reads it the same way, as a floor on its attribute-aware risk.")
    decoding.add_argument(
        "--cond_beam_branch_mode", type=str, default=DEFAULT_BRANCH_MODE,
        choices=list(BRANCH_MODES),
        help="--decoding_strategy cond_beam only (cond_beam_attr ignores it): "
             "how the branch set is built at a step whose gate opened. 'central' (default) branches into the "
             "meaning consensus -- the alternatives whose total meaning distance "
             "d_j = sum_{i != j} (1 - K_M[j,i]) clears "
             "--cond_beam_distance_threshold. 'diverse' branches into the top "
             "--cond_beam_max_branch alternatives by the attribute-conditional "
             "dispersion d_j = sum_{i != j} K_C[j,i] (1 - K_M[j,i]) instead: the "
             "ones that make the belief's attribute and mean something else by it, so "
             "the beams carry the disagreements about a settled attribute rather than "
             "paraphrases of it. That is Eq. 10's own summand without the eta "
             "weights, and the attribute gate is what stops it degenerating into "
             "'branch into the tail' -- an alternative about something else has "
             "K_C ~ 0 however far its meaning sits. Selection is by rank there, so "
             "--cond_beam_max_branch is the operative control and "
             "--cond_beam_distance_threshold becomes an optional floor instead of "
             "a ceiling. The gate and the pruning score are unchanged either way, "
             "so the two modes isolate what the branch set is worth.")
    decoding.add_argument(
        "--cond_beam_max_branch", type=int, default=None,
        help="--decoding_strategy cond_beam / cond_beam_attr: cap on successors "
             "per beam per step, the argmax first and then the alternatives "
             "--cond_beam_branch_mode ranks highest (the most meaning-central "
             "under 'central', the most attribute-conditionally dispersed under "
             "'diverse', where this is also the N of 'the top-N most dispersed'; "
             "the largest attribute-aware risk under cond_beam_attr). "
             "The argmax counts against the cap, so 1 disables branching. "
             "Default --num_beams.")
    decoding.add_argument(
        "--cond_beam_risk_weight", type=float, default=0.0,
        help="--decoding_strategy cond_beam / cond_beam_attr: lambda in the "
             "pruning score sum log p - lambda * sum R_j, charging each emitted token the Eq. 10 "
             "attribute-conditional Bayes risk it was chosen at. Default 0.0 prunes on "
             "log-probability alone -- which means the meaning cutoff only decides "
             "which alternatives are offered to a pruning step that ranks them by "
             "likelihood, so a meaning-central but unlikely continuation is proposed "
             "and then discarded. A positive lambda lets it survive, making the "
             "search optimize the MBR objective over sequences where --decoding_"
             "strategy mbr optimizes it greedily per token. R_j is in [0, 1) under "
             "the RBF kernel and log p is in nats, so lambda ~ 1 trades one nat for "
             "one unit of risk; sweep it. Note a non-zero lambda makes the score "
             "stop being a log-probability, so --length_penalty no longer means "
             "what it does in HF beam search. Under cond_beam_attr R_j is the "
             "attribute-aware risk, and a token whose risk is inf (no other "
             "alternative shares its attribute) scores -inf.")
    decoding.add_argument(
        "--cond_beam_keep_argmax", action=argparse.BooleanOptionalAction,
        default=True,
        help="--decoding_strategy cond_beam / cond_beam_attr: give the most "
             "probable alternative a beam whether or not it clears the meaning cutoff "
             "(default). Branching then adds to the continuation the model would "
             "have emitted anyway, so the greedy path stays in the search and a "
             "promoted alternative has to out-score it over the rest of the "
             "sequence. Pass --no-cond_beam_keep_argmax to build the branch set "
             "from the alternatives --cond_beam_branch_mode selects alone: a likely "
             "token the branch rule did not pick then gets no beam, the search need "
             "not contain the greedy path, and the answer can be less probable than "
             "greedy's. "
             "Note that with the argmax kept, --num_beams 1 is exactly greedy -- "
             "the meaning rule needs width to act through.")
    decoding.add_argument(
        "--kernel_masks", type=_optional_str, default=None,
        choices=list(KERNEL_MASK_MODES),
        help="Switch the post-hoc token-type masks on for every kernel K_M / K_C "
             "the decoding reads -- the risk of mbr / mbr_original / mbr_attr "
             "/ --record_risk, and the gate, branch set and risk penalty of "
             "cond_beam / cond_beam_attr. The value is the function-word mode, as metric "
             "'targeted' is post-hoc: 'low' pushes function-word alternatives "
             "away from everything, 'equidistant' places them on the circumsphere "
             "of the content alternatives; both also write the number rule (attribute "
             "high / meaning low) and the punctuation rule (--kernel_punctuation) "
             "into the kernels. Per step the top-N candidates are typed off their token "
             "pieces exactly as a stored step is post-hoc. A function-word "
             "alternative is then never emitted by an MBR rule nor promoted into "
             "a branch set (its masked row is a constant, not a measurement), but "
             "it still enters the other alternatives' risks and the gate H(M|C). "
             "Default 'none': raw encoder kernels, as before.")
    decoding.add_argument(
        "--kernel_punctuation", type=str, default=DEFAULT_KERNEL_PUNCTUATION,
        choices=list(KERNEL_PUNCTUATION_MODES),
        help="With --kernel_masks: what a pair of punctuation alternatives gets "
             f"in both K_M and K_C. {DEFAULT_KERNEL_PUNCTUATION!r} (default): "
             "separate attributes with separate meanings ('low'), also past the "
             "--kernel_type_gate within-type high, so ',' and '.' no longer "
             "shield each other from the risk. 'high' is the post-hoc rule (one "
             "attribute, one meaning) and what every decoding run before this flag "
             "used. Decoding only: the post-hoc masks stay 'high'. Records carry "
             "it as kernel_masks['punctuation']; a dict without the key is 'high'.")
    decoding.add_argument(
        "--kernel_type_gate", type=_optional_str, default=None,
        choices=list(TYPE_GATES),
        help="With --kernel_masks: the attribute-kernel type gate of the post-hoc "
             "metric spec ('cross-low': cross-type pairs low, within-type pairs "
             "high on K_C). Default 'none'.")
    decoding.add_argument(
        "--kernel_name_mask", type=_optional_str, default=None,
        choices=list(NAME_MASKS),
        help="With --kernel_masks: the name / title rule of the post-hoc metric "
             "spec ('hard': two different capitalised words are one attribute with "
             "different values; a name against a non-name is low in both "
             "kernels). Default 'none'.")
    decoding.add_argument(
        "--sem_beam_uncertainty_weight", type=float, default=0.0,
        help="--decoding_strategy sem_beam: lambda in the pruning score "
             "sum_t [log p(y_t) +- lambda H(M|C)_t] (the sign is "
             "--sem_beam_uncertainty_mode), charging a hypothesis the "
             "attribute-conditional VNE of the step it stands at -- the price of "
             "walking into a slot whose alternatives share an attribute and "
             "disagree about its value. Every continuation of that hypothesis "
             "carries the same amount, so what it ranks is hypotheses and not "
             "tokens: it decides whether to stand at an unsettled slot, never "
             "which value to take there (that is --sem_beam_risk_weight). "
             "H(M|C) is ~0 at the function-word and punctuation forks a "
             "likelihood beam gains from, so those are left alone. sem_beam "
             "expands every beam over the full vocabulary either way -- this "
             "steers the pruning, not the branch set. Default 0.0, the plain "
             "beam. log p is in nats and H(M|C) is in [0, 1], so lambda ~ 1 "
             "trades one nat for one unit of conditional dispersion; sweep it. "
             "Needs both encoders.")
    decoding.add_argument(
        "--sem_beam_uncertainty_mode", type=str,
        default=DEFAULT_SEM_BEAM_UNCERTAINTY_MODE,
        choices=list(SEM_BEAM_UNCERTAINTY_MODES),
        help="--decoding_strategy sem_beam: which way "
             "--sem_beam_uncertainty_weight pushes. 'evade' (default) "
             "subtracts lambda H(M|C), so the search prefers continuations "
             "that never commit to an unsettled fact -- a different phrasing, "
             "a fact the model is sure of, or nothing at all -- and is what "
             "every run before this flag did. 'seek' adds it, so the search "
             "walks toward the unsettled slots instead: the control that says "
             "how much of 'evade' is the attribute-conditional signal and how much "
             "is just a penalty on entropy-heavy steps, and the setting to use "
             "when the point is to surface what the model is unsure about.")
    decoding.add_argument(
        "--sem_beam_risk_weight", type=float, default=0.0,
        help="--decoding_strategy sem_beam: rho in the pruning score "
             "sum_t [log p(y_t) +- rho R_t(y_t)] (the sign is "
             "--sem_beam_risk_mode), charging each token the "
             "attribute-conditional Bayes risk of the alternative it is. Unlike "
             "--sem_beam_uncertainty_weight this is a property of the token, "
             "so it separates one continuation of a hypothesis from another: "
             "it is the term that decides *which* value to take at a slot. "
             "The search ranks the whole vocabulary while R is defined over "
             "the top-N view, so a token from outside that view is charged the "
             "belief's expected risk sum_i eta_i R_i -- the value that leaves "
             "it neither rewarded nor punished relative to its step. Default "
             "0.0. R is in [0, 1) under the RBF kernel and log p is in nats, "
             "so rho ~ 1 trades one nat for one unit of risk; sweep it. Needs "
             "both encoders.")
    decoding.add_argument(
        "--sem_beam_risk_mode", type=str, default=DEFAULT_SEM_BEAM_RISK_MODE,
        choices=list(SEM_BEAM_RISK_MODES),
        help="--decoding_strategy sem_beam: which way --sem_beam_risk_weight "
             "pushes. 'agree' (default) subtracts rho R, so the meaning "
             "consensus wins -- the sign --cond_beam_risk_weight uses, and the "
             "rule --decoding_strategy mbr applies greedily per token, here "
             "applied over whole sequences instead. 'diverse' adds it, so the "
             "readings that dispute an attribute the rest of the belief shares win. "
             "Same search and same candidates either way, so the pair isolates "
             "what the risk direction is worth.")
    decoding.add_argument(
        "--sem_beam_risk_kind", type=str, default=DEFAULT_SEM_BEAM_RISK_KIND,
        choices=list(SEM_BEAM_RISK_KINDS),
        help="--decoding_strategy sem_beam: which risk --sem_beam_risk_weight "
             "charges. 'cond' (default) is Eq. 10, R_j = sum_i eta_i K_C[j,i] "
             "(1 - K_M[j,i]); 'attr' is the attribute-normalized risk of mbr_attr, "
             "which is what stops an alternative nobody shares an attribute with "
             "scoring ~0 for it; 'joint' is 1 - sum_i eta_i K_M[j,i] K_C[j,i], "
             "MBR with the product kernel as the utility, i.e. Eq. 10 plus the "
             "belief mass that does not make j's attribute -- an off-attribute "
             "alternative is charged ~1 - eta_j instead of ~0, and a pure value "
             "slot gets Eq. 10 unchanged. Which kind fits depends on "
             "--sem_beam_risk_mode, because the attribute gate only helps in one "
             "direction: 'agree' (minimize R) wants 'joint' or 'attr' without "
             "its self-term, since under 'cond' (and 'attr' with it) an "
             "off-attribute alternative has every K_C ~ 0, a risk of ~0, and so "
             "wins -- the failure the greedy mbr argmin shows. 'diverse' "
             "(maximize R) wants 'cond', since keeping the gate multiplicative "
             "is what suppresses those same alternatives when the score hunts "
             "the largest R; 'attr' is a mean and cannot tell a dispute with "
             "one straggler from one with a third of the belief. An 'attr' "
             "+inf (no other alternative shares the attribute) is charged the "
             "belief's expected risk, as an out-of-view token is. "
             "--mbr_attr_weighted and --sem_beam_attr_self apply to 'attr'.")
    decoding.add_argument(
        "--sem_beam_attr_self", action=argparse.BooleanOptionalAction,
        default=DEFAULT_SEM_BEAM_ATTR_SELF,
        help="--decoding_strategy sem_beam under --sem_beam_risk_kind attr: "
             "keep the candidate j itself in both sums of its risk, "
             "R_j = sum_i w_i K_C[j,i] (1 - K_M[j,i]) / sum_i w_i K_C[j,i] "
             "with i = j included (default). The numerator's self-term is 0 "
             "(K_M[j,j] = 1), so this adds w_j to the denominator: Eq. 10 "
             "divided by j's whole attribute mass. An alternative no other "
             "alternative shares an attribute with then scores ~0 instead of its "
             "mean meaning distance (or +inf), and under eta weighting a "
             "likely candidate's risk is lowered. Pass --no-sem_beam_attr_self "
             "for the mbr_attr risk as it is (self-term left out), which every "
             "sem_beam attr run before this flag used. mbr_attr and "
             "cond_beam_attr are unaffected. Not in the output filename; "
             "records carry it as sem_beam_attr_self.")
    decoding.add_argument(
        "--sem_beam_logp_weight", type=float,
        default=DEFAULT_SEM_BEAM_LOGP_WEIGHT,
        help="--decoding_strategy sem_beam: w_p on the log-probability term of "
             "the pruning score, sum_t [w_p log p(y_t) +- lambda H(M|C)_t +- "
             f"rho R_t]. Default {DEFAULT_SEM_BEAM_LOGP_WEIGHT} leaves it in "
             "nats, which is the unit lambda and rho are priced against -- so "
             "lowering it is the same sweep as raising both of them, and it is "
             "a scale rather than a fifth option. 0 is the one qualitative "
             "setting: the score is then purely semantic and the model's own "
             "preference among its candidates is gone from the ranking. At 0 "
             "the run must also set --sem_beam_risk_weight (H(M|C) is measured "
             "per hypothesis and is identical for all of its continuations, so "
             "on its own it would leave the search ranking tokens by id) and "
             "--sem_beam_action_space topn (over the full vocabulary every "
             "candidate outside the top-N carries the same imputed risk and "
             "they would tie exactly); both are refused before the first "
             "token. --sem_beam_logp_weight 0 --sem_beam_risk_weight r "
             "--sem_beam_risk_mode agree --sem_beam_action_space topn is beam "
             "search with Eq. 10 as the whole objective -- what "
             "--decoding_strategy mbr does greedily per token. Note any value "
             "other than 1 makes the score stop being a log-probability, so "
             "--length_penalty stops meaning what HF means by it.")
    decoding.add_argument(
        "--sem_beam_action_space", type=str,
        default=DEFAULT_SEM_BEAM_ACTION_SPACE,
        choices=list(SEM_BEAM_ACTION_SPACES),
        help="--decoding_strategy sem_beam: what the search ranks at each "
             "step. 'vocab' (default) is HF's beam search -- every hypothesis "
             "expanded over the whole vocabulary, which is what makes an "
             "unguided run token-identical to 'beam', and also what leaves "
             "some ranked candidates with no R_i of their own (they are "
             "charged the belief's expected risk instead). 'topn' ranks only "
             "each hypothesis's own --top_n alternatives: the "
             "sample-restricted action space the Bayes risk is defined over, "
             "and the one mbr / cond_beam already work under, so every "
             "candidate carries a measured R_i and nothing is imputed. The "
             "cost is that the search is then no longer HF's -- a token the "
             "model ranks below N can never be taken however far ahead the "
             "hypothesis is, and a hypothesis can only finish at a step whose "
             "top-N holds an EOS (--max_new_tokens still forces one). At "
             "--top_n 20 both are rare; beam_stats['n_out_of_view'] counts "
             "the first on any 'vocab' run. Set it per run, not per weight: "
             "use the same value for every cell of a comparison, or the "
             "lambda cells and the rho cells stop being the same search.")
    decoding.add_argument(
        "--sem_beam_rerank_weight", type=float, default=0.0,
        help="--decoding_strategy sem_beam: subtracted as this times mean_t "
             "H(M|C) from each finished hypothesis's length-normalized score "
             "before the answer is picked -- the re-rank weight, a third knob, "
             "not --sem_beam_risk_weight. It reuses what the search already "
             "measured, so it is free, and with both search weights at 0 it is "
             "the only thing that acts: the search is then a plain likelihood "
             "beam and this picks the least committal of the answers it found. "
             "Default 0.0 (the search's own order). Needs both encoders.")
    decoding.add_argument(
        "--sem_beam_entropy_threshold", type=float,
        default=DEFAULT_SEM_BEAM_ENTROPY_THRESHOLD,
        help=f"--decoding_strategy sem_beam: hypotheses whose top-N entropy is "
             f"at or below this are charged nothing and skip the encoders "
             f"(default {DEFAULT_SEM_BEAM_ENTROPY_THRESHOLD}). H(M|C) cannot "
             f"exceed that normalized entropy, so this bounds what a skipped "
             f"step could have cost; it is a cost control, not a second gate -- "
             f"for --sem_beam_uncertainty_weight. It is NOT bounded that way for "
             f"--sem_beam_risk_weight: R_j <= 1 - eta_j, so at a peaked step only "
             f"the dominant alternative has a small risk while the others "
             f"approach 1, and 'attr' divides eta_j out entirely. Skipping "
             f"charges 0 to every candidate and erases that spread, which under "
             f"--sem_beam_risk_mode diverse disables the term precisely on the "
             f"confident steps. Set this at or near 0 for a rho run. "
             f"A skipped hypothesis's R is 0 for every one of its tokens too, "
             f"which under --sem_beam_risk_kind cond is the measurement (a "
             f"peaked belief's Eq. 10 risk really is ~0) and cannot reorder "
             f"its own continuations either way. "
             f"Unrelated to --mbr_entropy_threshold, which decides which token "
             f"the MBR rules emit.")
    decoding.add_argument(
        "--dola_layers", type=str, default=DEFAULT_DOLA_LAYERS,
        help=f"--decoding_strategy dola: the earlier layers the final one is "
             f"contrasted against. '{DOLA_LAYER_MODES[0]}' is the lower half "
             f"of the blocks (the first 20 of a model deeper than 40), "
             f"'{DOLA_LAYER_MODES[1]}' the upper half (the last 20), or name "
             f"them outright as a comma-separated list ('18,20'; layer 0 is "
             f"the embedding, and the reference code starts at 2 when the "
             f"embeddings are tied). The paper and the HF repo put 'low' on "
             f"long-answer generation and 'high' on short-answer QA, so the "
             f"default here is '{DEFAULT_DOLA_LAYERS}' -- factscore_bio and "
             f"longfact are the long-answer case. Pass 'high' for trivia_qa. "
             f"Not in the output filename: one --exp_name per setting.")
    decoding.add_argument(
        "--dola_repetition_penalty", type=float,
        default=DEFAULT_DOLA_REPETITION_PENALTY,
        help=f"--decoding_strategy dola: the repetition penalty DoLa comes "
             f"with (default {DEFAULT_DOLA_REPETITION_PENALTY}, what the "
             f"reference implementation asks for -- it warns below 1.2). The "
             f"contrast sharpens the distribution onto whatever the upper "
             f"layers favour and loops without one, which is why the method "
             f"has it; note that it also makes 'dola' differ from 'greedy' in "
             f"two ways at once, so pass 1.0 for the layer contrast alone.")
    decoding.add_argument(
        "--dola_custom_generate", type=str, default=DOLA_CUSTOM_GENERATE,
        help=f"--decoding_strategy dola: where the decoding itself comes from. "
             f"transformers dropped DoLa from the library in v5 and the "
             f"authors' code now lives in the custom_generate repo "
             f"'{DOLA_CUSTOM_GENERATE}' (the default), which generate() "
             f"fetches from the Hub and runs. A local directory with the same "
             f"custom_generate/generate.py layout works in its place, which is "
             f"how a node with no outbound network runs this baseline. Remote "
             f"code either way: the call passes trust_remote_code=True.")
    decoding.add_argument(
        "--contrastive_penalty_alpha", type=float,
        default=DEFAULT_CONTRASTIVE_PENALTY_ALPHA,
        help=f"--decoding_strategy contrastive: alpha, how much of the score "
             f"is the degeneration penalty rather than the likelihood "
             f"(default {DEFAULT_CONTRASTIVE_PENALTY_ALPHA}, the paper's "
             f"pairing with --contrastive_top_k "
             f"{DEFAULT_CONTRASTIVE_TOP_K}). Raising it buys less repetition "
             f"at less fluency. It must stay above 0: generate() routes on "
             f"alpha > 0 and k > 1 and runs plain GREEDY search outside that "
             f"without saying so, which would write a second copy of the "
             f"greedy baseline under the contrastive name -- so 0 is refused "
             f"here instead. Not in the output filename: one --exp_name per "
             f"setting.")
    decoding.add_argument(
        "--contrastive_top_k", type=int, default=DEFAULT_CONTRASTIVE_TOP_K,
        help=f"--decoding_strategy contrastive: k, how many of the model's "
             f"most probable tokens the degeneration penalty ranks (default "
             f"{DEFAULT_CONTRASTIVE_TOP_K}). Each candidate is expanded one "
             f"step for its hidden state, so this is the per-step cost. "
             f"Unrelated to --top_n, which is the post-hoc alternatives view a "
             f"run records; must be > 1 for the reason above.")
    decoding.add_argument(
        "--contrastive_low_memory", action="store_true",
        help="--decoding_strategy contrastive: expand the "
             "--contrastive_top_k candidates one at a time instead of as one "
             "batch of k. The rule needs a forward pass per candidate per step "
             "to read its hidden state, and batched that is a pass of batch k "
             "over a KV cache replicated k times -- which makes this the "
             "memory-hungriest baseline here, roughly k times greedy's "
             "footprint. Sequential runs k passes of batch 1 and crops the "
             "cache back after each. The arithmetic is the same either way, so "
             "the answers are identical and only the cost moves: reach for this "
             "when a long-answer run OOMs on a model large enough to fill the "
             "card on its own, not otherwise. Default off (batched, faster).")
    decoding.add_argument(
        "--contrastive_custom_generate", type=str,
        default=CONTRASTIVE_CUSTOM_GENERATE,
        help=f"--decoding_strategy contrastive: where the decoding itself "
             f"comes from, as --dola_custom_generate is for DoLa. transformers "
             f"5 moved contrastive search out of the library into "
             f"'{CONTRASTIVE_CUSTOM_GENERATE}' (the default), and on this "
             f"version --contrastive_penalty_alpha alone no longer suffices: "
             f"generate() routes to the moved implementation and then refuses "
             f"it with 'requires trust_remote_code=True'. Naming the repo is "
             f"what the library's own deprecation warning asks for. A local "
             f"directory with the same custom_generate/generate.py layout "
             f"works in its place, for a node with no outbound network.")
    decoding.add_argument(
        "--uniform_eta", action="store_true",
        help="Weight a step's top-N alternatives 1/N each instead of eta_i "
             "wherever this run *measures* something semantic: H(M|C) "
             "(--sem_beam_uncertainty_weight, --cond_beam_vne_threshold), the "
             "Bayes risk R (--sem_beam_risk_weight, --cond_beam_risk_weight, "
             "the mbr/mbr_attr argmin) and the neutral R_bar an out-of-view "
             "candidate is charged. This is --use_uniform's rule at decoding "
             "time, and it is the control that says how much of a semantic "
             "term is semantics: an eta-weighted dispersion at a peaked step "
             "is small because eta is peaked, not because the alternatives "
             "agree, so lambda and rho are in part paying for the entropy "
             "again. Uniform weights price every alternative the model put in "
             "the view equally, which makes a confident step's risk and VNE "
             "comparable with an unsettled one's. "
             "It does NOT touch log p (the likelihood term is not a "
             "measurement), the entropy gates (--sem_beam_entropy_threshold, "
             "--mbr_entropy_threshold: those decide *where* to measure, this "
             "decides *how*, and a uniform belief's entropy is 1 by "
             "construction), or the eta tie-breaks -- the argmin's tie toward "
             "the likelier alternative and --cond_beam_keep_argmax still read "
             "the real belief. Recorded as 'uniform_eta' in the generations "
             "and in beam_stats. Default off (eta-weighted).")
    decoding.add_argument(
        "--record_risk", action="store_true",
        help="Store the attribute-conditional Bayes risk at every step of a *baseline* "
             "strategy without letting it influence the choice, so greedy/sampling/"
             "beam runs carry a risk trajectory comparable to the MBR ones. Loads "
             "the encoders and costs two encoder passes per step. On cond_beam, "
             "whose own signal is H(M|C), this adds the Eq. 10 risk as 'bayes_risk' "
             "alongside it at no extra encoder cost.")


def construct_prompt(question, task_type = 'qa'):
    """The user turn of the chat prompt for one question."""
    if task_type == 'qa': 
        return f"You are a helpful assistant. Answer the following question in one single, short sentence. Only output this sentence. {question}" 
    elif task_type == 'bio': 
        return f"You are a helpful assistant. {question}" 
    
