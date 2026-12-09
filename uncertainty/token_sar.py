"""TokenSAR -- "Shifting Attention to Relevance" (https://arxiv.org/abs/2307.01379).

Scoring is the lm-polygraph reference implementation itself:
:func:`token_level_sar_scores` and :func:`token_sar_sequence` are ported verbatim,
and the claim-level estimator (``TokenSARClaim``) sums ``E_t`` over a claim's tokens:

    R(t_i)  = 1 - token_similarity(t_i)
    R~(t_i) = R(t_i) / sum_j R(t_j)             # normalized over the generation
    E(t_i)  = -log p(t_i | x, s_<i) * R~(t_i)

The one part that is *not* ported is the ``token_similarity`` stat;
:func:`token_similarities` produces it from the SAR paper's leave-one-out definition.

It is a relevance-weighted negative log-likelihood, where a token's relevance is
how much the sentence embedding of the *whole* answer moves when that token is
dropped. The sequence-level TokenSAR is ``sum_i E(t_i)`` and the claim-level
estimator sums ``E`` over the tokens aligned to a claim -- so, exactly as for CCP
and the entropies, this module returns the **per-step** ``E(t_i)``; summing them
over a claim's tokens reproduces the official claim-level reduction.

Unlike CCP and SE this needs no NLI model, but it does need one similarity model
call per generated token, each over a full-length answer, so it is timed as its
own stage ('token_sar_relevance' + 'metric/token_sar') like the other reference
metrics. The similarity model is ``--token_sar_model``: the paper's STS
cross-encoder by default, or any SentenceTransformer as a bi-encoder
(``--token_sar_model_type bi-encoder``), e.g. the run's own meaning encoder.
"""

import logging

import numpy as np
import torch

from contextlib import contextmanager

from utils.step_logits import StepLogits


@contextmanager
def _null_track(stage, items=0):
    """No-op stand-in for StageTimer.track when timing is disabled."""
    yield


class TokenRelevanceModel:
    """Similarity model behind the relevance term ``1 - sim(full, leave-one-out)``.

    ``model_type='cross-encoder'`` follows the paper, which scores the two texts
    jointly with an STS cross-encoder. ``model_type='bi-encoder'`` embeds each
    distinct text once with a SentenceTransformer and takes cosine similarity;
    that is cheaper (``n + 1`` encodes instead of ``n`` pair passes) and lets the
    pipeline reuse a model it already loads, at the cost of departing from the
    paper's scorer.
    """

    def __init__(self, model_id='cross-encoder/stsb-roberta-large',
                 model_type='cross-encoder', batch_size=32, device=None, fp16=False,
                 clip_similarity=False):
        assert model_type in ('cross-encoder', 'bi-encoder'), model_type
        self.model_id = model_id
        self.model_type = model_type
        self.batch_size = batch_size
        # The reference computes R = 1 - sim with no clamping; clipping is opt-in.
        self.clip_similarity = clip_similarity

        if device is None:
            if torch.cuda.is_available():
                device = 'cuda'
            elif getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'
        self.device = device

        if model_type == 'cross-encoder':
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(model_id, device=device)
            from utils.precision import to_half_precision
            to_half_precision(self.model.model, model_id, fp16=fp16, device=device)
        else:
            from sentence_transformers import SentenceTransformer
            if isinstance(model_id, SentenceTransformer):
                self.model = model_id
            else:
                from utils.peft_adapters import ensure_adapter_weights
                self.model = SentenceTransformer(model_id)
                # A tuned (LoRA) bi-encoder must not silently degrade to its base model.
                ensure_adapter_weights(self.model, model_id)
            self.model.tokenizer.truncation_side = "left"
            self.model.eval()
            # Gemma encoders go to bfloat16 (fp16 -> NaN); an encoder shared with the
            # pipeline that load_embedder cast already is left as it is.
            from utils.precision import to_half_precision
            to_half_precision(self.model, None if isinstance(model_id, SentenceTransformer) else model_id,
                              fp16=fp16, device=self.model.device)

    @torch.inference_mode()
    def similarity(self, full_text, variants):
        """Similarity of ``full_text`` against each string in ``variants``.

        Returned raw, as the reference uses them (``R = 1 - sim``). Set
        ``clip_similarity=True`` to clamp into [0, 1] instead: an STS cross-encoder
        can overshoot, and a negative relevance flips the sign of that token's
        contribution -- but clamping is a deviation from the published formula.
        """
        if not variants:
            return np.zeros(0, dtype=float)

        if self.model_type == 'cross-encoder':
            scores = self.model.predict([(full_text, v) for v in variants],
                                        batch_size=self.batch_size,
                                        show_progress_bar=False)
            scores = np.asarray(scores, dtype=float).reshape(-1)
        else:
            # The full text is encoded once and reused for every comparison.
            ems = self.model.encode([full_text] + list(variants), normalize_embeddings=True,
                                    batch_size=self.batch_size, show_progress_bar=False,
                                    convert_to_numpy=True)
            scores = np.asarray(ems[1:] @ ems[0], dtype=float)
        return np.clip(scores, 0.0, 1.0) if self.clip_similarity else scores


def greedy_log_likelihoods(step_sequences, gen_ids):
    """``log p(t_i | x, s_<i)`` of each generated token, from the stored distribution.

    Read straight off the step's distribution rather than reusing
    ``seq_tokens['ln_prob']``: the latter is the log-probability under the
    *renormalized top-k* distribution built by ``generate_subsequences``, whereas
    TokenSAR weights the model's true token likelihood.

    Exact under either storage format. A compact step record keeps the emitted
    token's raw logit -- even when the step ranked it below the stored top-K -- and
    the full-vocabulary ``logsumexp``, and their difference *is* the full-vocabulary
    log-probability that a softmax over the whole vector would return.
    """
    n = min(len(step_sequences), len(gen_ids))
    if len(step_sequences) != len(gen_ids):
        logging.warning(f'TokenSAR: {len(step_sequences)} steps vs {len(gen_ids)} generated '
                        f'tokens; using the first {n}.')
    lls = np.empty(n, dtype=float)
    for i in range(n):
        view = StepLogits.from_step(step_sequences[i], chosen_id=gen_ids[i])
        lp = view.log_prob(gen_ids[i])
        if lp is None:
            raise ValueError(
                f'TokenSAR: step {i} stores neither the logit of its emitted token '
                f'{gen_ids[i]} nor the full vocabulary, so its likelihood is not '
                f'recoverable. Drop token_sar from --baselines, or regenerate.')
        lls[i] = lp
    return lls


def token_similarities(question, gen_ids, tokenizer, sim_model, timer=None,
                       stage_prefix='token_sar'):
    """The ``token_similarity`` stat: ``sim(x + s, x + s \\ t_i)`` per generated token.

    This is the input the reference estimator consumes. Producing it is the part
    that is *not* ported: the leave-one-out construction below follows the SAR
    paper's definition (drop token ``i`` from the answer, re-score the pair
    against the full answer).

    Args:
        question (str | None): prompt, prepended to both texts as elsewhere in the
            pipeline.
        gen_ids (list[int]): generated token ids.
        tokenizer: tokenizer used to decode the leave-one-out variants.
        sim_model (TokenRelevanceModel): similarity backend.
        timer: optional ``utils.timing.StageTimer``.
        stage_prefix (str): namespace for this call's timing stages.

    Returns:
        np.ndarray: similarity of each leave-one-out variant to the full answer,
        shape ``(len(gen_ids),)``.
    """
    _track = timer.track if timer is not None else _null_track
    stage = (lambda name: f'{stage_prefix}/{name}') if stage_prefix else (lambda name: name)

    gen_ids = list(gen_ids)
    n = len(gen_ids)
    if n == 0:
        return np.zeros(0, dtype=float)

    with _track(stage('prepare'), items=n):
        def render(ids):
            text = tokenizer.decode(ids, skip_special_tokens=True)
            return f'{question} {text}' if question is not None else text

        full_text = render(gen_ids)
        # Dropping a special token leaves the rendered text unchanged, which gives
        # that token a relevance of 0 -- the intended behaviour.
        variants = [render(gen_ids[:i] + gen_ids[i + 1:]) for i in range(n)]

    with _track(stage('similarity'), items=n):
        sims = sim_model.similarity(full_text, variants)

    return sims


def token_relevances(*args, **kwargs):
    """``R = 1 - token_similarity``, for diagnostics.

    The reference forms this internally; the pipeline passes the *similarity* to
    :func:`token_level_sar_scores` and keeps this only for inspection.
    """
    return 1.0 - token_similarities(*args, **kwargs)


def token_level_sar_scores(stats):
    """Per-token TokenSAR scores -- the reference implementation, verbatim.

    Ported unchanged from the reference::

        R_t      = 1 - token_similarity
        R_t_norm = R_t / R_t.sum()
        E_t      = -log_likelihoods * R_t_norm

    Args:
        stats (dict): ``'greedy_log_likelihoods'`` and ``'token_similarity'``,
            each a batch (one entry per generation), exactly as the reference
            estimator consumes them.

    Returns:
        list[np.ndarray]: ``E_t`` per generation.

    Note the reference does not guard ``R_t.sum() == 0``; that case yields NaN/inf
    rather than a fallback, and is only reachable when every leave-one-out variant
    is scored perfectly similar to the full answer. It is reported by
    :func:`token_sar_scores` but deliberately not repaired.
    """
    batch_log_likelihoods = stats["greedy_log_likelihoods"]
    batch_token_similarity = stats["token_similarity"]

    all_E_t = []
    for log_likelihoods, token_similarity in zip(
        batch_log_likelihoods, batch_token_similarity
    ):
        log_likelihoods = np.array(log_likelihoods)
        R_t = 1 - token_similarity
        R_t_norm = R_t / R_t.sum()
        E_t = -log_likelihoods * R_t_norm
        all_E_t.append(E_t)
    return all_E_t


def token_sar_sequence(stats):
    """Sequence-level TokenSAR, verbatim from the reference ``TokenSAR.__call__``.

    ``np.array([E_t.sum() for E_t in all_E_t])`` -- higher = more uncertain.
    """
    return np.array([E_t.sum() for E_t in token_level_sar_scores(stats)])


def token_sar_scores(log_likelihoods, token_similarity):
    """Single-generation adapter around :func:`token_level_sar_scores`.

    Wraps one generation into the reference's batch form and delegates, so there
    is exactly one implementation of the arithmetic. ``token_similarity`` is the
    *similarity* stat (not the relevance): the reference forms ``1 - similarity``
    itself.
    """
    log_likelihoods = np.asarray(log_likelihoods, dtype=float)
    token_similarity = np.asarray(token_similarity, dtype=float)
    n = min(len(log_likelihoods), len(token_similarity))
    if n == 0:
        return np.zeros(0, dtype=float)
    if np.isclose((1 - token_similarity[:n]).sum(), 0.0):
        logging.warning('TokenSAR: total token relevance is 0 for this generation; '
                        'the reference formula divides by it, so the scores are not finite.')
    return token_level_sar_scores({
        "greedy_log_likelihoods": [log_likelihoods[:n]],
        "token_similarity": [token_similarity[:n]],
    })[0]


def compute_token_sar(question, gen_ids, step_sequences, tokenizer, sim_model,
                      timer=None, stage_prefix='token_sar'):
    """Convenience wrapper: similarities + log-likelihoods -> per-step ``E(t_i)``.

    Returns ``(scores, similarities, log_likelihoods)``.
    """
    sims = token_similarities(question, gen_ids, tokenizer, sim_model,
                              timer=timer, stage_prefix=stage_prefix)
    lls = greedy_log_likelihoods(step_sequences, gen_ids)
    return token_sar_scores(lls, sims), sims, lls
