"""Semantic Density, adapted from the official lm-polygraph implementation
(``SemanticDensity``, https://arxiv.org/abs/2405.13845).

The official estimator is *sequence*-level. For one input it takes the greedy
answer plus ``m`` sampled answers and forms

    SD = sum_i w_i * k_i / sum_i w_i

over the deduplicated samples plus the greedy answer, where

    w_i = P(sample_i) ** (1 / |sample_i|)          # length-normalized probability
    d_i = P_contra(greedy, sample_i) + P_neutral(greedy, sample_i) / 2
    k_i = max(0, 1 - d_i)                          # semantic kernel

and the greedy answer enters with ``k = 1`` (it is identical to itself). Note
what is used are the *soft* NLI probabilities in the forward direction only
(greedy as premise, sample as hypothesis) -- unlike SE and CCP, which use hard
labels and merge both directions. A neutral sample is counted as half a
contradiction: it does not support the answer, but it does not refute it either.
The official estimator reports ``-SD`` so that higher = more uncertain.

Adaptation to this pipeline
---------------------------
Everything here is *per generation step*, as for the other reference metrics:
the alternatives of a step play the role of the samples and the generated
("chosen") alternative plays the role of the greedy answer. So per step

    SD_t = [ sum_{i != chosen} w_i * k_i + w_chosen ] / [ sum_i w_i ]

with ``k_i`` built from the NLI probabilities of (chosen alternative,
alternative i). Two consequences of the step-level view:

* the chosen alternative is *inside* the alternative set here, so it is taken
  out of the sample sum and re-added as the greedy term instead of being scored
  against itself;
* the alternatives of a step differ in exactly one token, so the natural weight
  is that token's probability (``weighting='token'``, the default). The literal
  port of the reference weight -- the length-normalized probability of the whole
  prefix-plus-alternative sequence -- is available as ``weighting='sequence'``,
  but because the prefix factor is shared by every alternative of a step, the
  ``1/len`` exponent flattens the weights towards uniform as the generation gets
  longer, which the sequence-level original never suffers from.

The per-step values are **densities**, i.e. higher = more confident; negate them
for the official sign.

Cost
----
The ``n - 1`` forward pairs this estimator needs -- ``(generated token,
alternative i)`` over the texts in :func:`nli_texts.alternative_texts` -- are
pairs SE (``i < j``) and CCP in ``fact_pref`` mode also score. This module builds
and requests its own pair set, and inside a ``models.nli.NLI.pair_cache`` block
(which ``compute_uncertainty.py`` opens per generation) the requests another
estimator already made are served from the cache.
"""

import numpy as np

from contextlib import contextmanager, nullcontext

from uncertainty.nli_texts import alternative_texts
from uncertainty.semantic_classes import CONTRADICTION, NEUTRAL


@contextmanager
def _null_track(stage, items=0):
    """No-op stand-in for StageTimer.track when timing is disabled."""
    yield


def _step_texts(step, question):
    """Texts compared by NLI for one step, aligned with the alternative ordering.

    The question-prefixed alternative texts every NLI consumer in this project
    compares (``nli_texts.alternative_texts``) -- the input-concatenated view,
    i.e. the reference's ``concat_input=True`` /
    ``concat_greedy_semantic_matrix_*`` default, where the NLI model sees the
    input plus the continuation rather than the continuation alone. Using
    *exactly* SE's texts is what makes this estimator's pairs cache hits rather
    than fresh forward passes; see :func:`compute_semantic_density_relations`.
    """
    return alternative_texts(step, question)


def compute_semantic_density_relations(seq_tokens, question, ellm, chosen_ids,
                                       timer=None, stage_prefix='semantic_density',
                                       max_batch=4096):
    """Soft NLI relation of every alternative to the generated token, per step.

    Mirrors the ``greedy_semantic_matrix_contra_forward`` /
    ``..._neutral_forward`` stats the reference estimator consumes: the
    *forward* direction only, with the generated ("greedy") alternative as
    premise and each remaining alternative as hypothesis. Pairs are collected
    across all steps of the generation and requested in one batched call;
    identical (premise, hypothesis) inputs are scored once.

    Called inside a ``models.nli.NLI.pair_cache`` block, the requests another
    estimator already made are answered from the cache -- see the module
    docstring. Called outside one, it scores every pair itself and the result is
    the same.

    Args:
        seq_tokens (list[dict]): per-step data from ``generate_subsequences``.
        question (str | None): prompt prefixed to the compared texts.
        ellm: NLI wrapper exposing ``check_probs_batch``.
        chosen_ids (list[int]): index of the generated alternative in each step.
        timer: optional ``utils.timing.StageTimer``.
        stage_prefix (str): namespace for this call's timing stages, so the NLI
            cost of Semantic Density is recorded separately from SE's and CCP's.

    Returns:
        list[dict]: one entry per step with keys ``'contra'`` and ``'neutral'``
            (``P(contradiction)`` / ``P(neutral)`` per alternative, 0.0 at the
            generated index itself), ``'unique_ids'`` (indices surviving the
            duplicate-text deduplication, the generated index excluded) and
            ``'chosen_idx'``.
    """
    _track = timer.track if timer is not None else _null_track
    stage = (lambda name: f'{stage_prefix}/{name}') if stage_prefix else (lambda name: name)

    steps_state = []
    batched_pairs = []
    pair_to_idx = {}

    # ---- phase 1: collect the generated-vs-alternative pairs of every step ----
    with _track(stage('nli/pair_build'), items=len(seq_tokens)):
        for step, chosen_idx in zip(seq_tokens, chosen_ids):
            texts = _step_texts(step, question)
            n = len(texts)
            chosen_text = texts[chosen_idx]

            # The reference deduplicates its samples by text (np.unique keeps the
            # first occurrence of each) before weighting them, so a sampler that
            # draws the same answer twice does not count it twice.
            seen = {}
            unique_ids = []
            for i, text in enumerate(texts):
                if i == chosen_idx or text in seen:
                    continue
                seen[text] = i
                unique_ids.append(i)

            mappings = []
            for i in unique_ids:
                pair_key = (chosen_text, texts[i])
                score_idx = pair_to_idx.get(pair_key)
                if score_idx is None:
                    score_idx = len(batched_pairs)
                    batched_pairs.append(pair_key)
                    pair_to_idx[pair_key] = score_idx
                mappings.append({'i': i, 'forward': score_idx})

            steps_state.append({'n': n, 'chosen_idx': chosen_idx,
                                'unique_ids': unique_ids, 'mappings': mappings})

    # ---- phase 2: score them ----
    scope = ellm.stage_scope(stage_prefix) if hasattr(ellm, 'stage_scope') else nullcontext()
    with _track(stage('nli/model'), items=len(batched_pairs)), scope:
        chunks = [ellm.check_probs_batch(batched_pairs[b:b + max_batch])
                  for b in range(0, len(batched_pairs), max_batch)]
    all_probs = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3), dtype=float)

    # ---- phase 3: read the two soft relations off the distributions ----
    relations_across_steps = []
    with _track(stage('nli/relations'), items=len(steps_state)):
        for state in steps_state:
            contra = np.zeros(state['n'], dtype=float)
            neutral = np.zeros(state['n'], dtype=float)
            for mapping in state['mappings']:
                contra[mapping['i']] = all_probs[mapping['forward'], CONTRADICTION]
                neutral[mapping['i']] = all_probs[mapping['forward'], NEUTRAL]
            relations_across_steps.append({'contra': contra, 'neutral': neutral,
                                           'unique_ids': state['unique_ids'],
                                           'chosen_idx': state['chosen_idx']})
    return relations_across_steps


def semantic_density_weights(seq_tokens, weighting='token'):
    """Per-alternative weights ``w_i`` for :func:`calc_semantic_density`.

    ``'token'`` (default): the alternative token's probability at this step --
    the step-level analogue of the reference's sample probability, since the
    alternatives of a step differ in exactly that token.

    ``'sequence'``: the literal port, ``P(prefix + alternative) ** (1 / len)``,
    with the length counted in tokens exactly as the reference counts sample
    tokens. See the module docstring for why this flattens along a generation.
    """
    assert weighting in ('token', 'sequence'), weighting

    weights = []
    for step in seq_tokens:
        if weighting == 'token':
            p = step['alternative_token_probs']
            p = np.asarray(p, dtype=np.float64)
            p = p / p.sum()
            p = p.tolist()
            weights.append(p)
            continue
        seq_probs = np.asarray(step['alternative_sequence_probs'], dtype=float)
        lengths = np.array([max(len(tokens), 1)
                            for tokens in step['alternative_sequence_tokens']], dtype=float)
        weights.append(seq_probs ** (1.0 / lengths))
    return weights


def calc_semantic_density(relations_across_steps, weights_across_steps):
    """Semantic Density per step from the soft relations and alternative weights.

    ``sum_i w_i * max(0, 1 - (P_contra_i + P_neutral_i / 2)) / sum_i w_i`` over
    the deduplicated alternatives, with the generated alternative contributing
    ``w_chosen`` to both sums (kernel 1). Returns ``None`` for a step whose
    weights sum to zero.

    Returned values are densities, i.e. **higher = more confident**; the official
    estimator reports the negated quantity.
    """
    densities = []
    for state, weights in zip(relations_across_steps, weights_across_steps):
        weights = np.asarray(weights, dtype=float)
        chosen_idx = state['chosen_idx']

        numerator = float(weights[chosen_idx])
        denominator = float(weights[chosen_idx])

        for i in state['unique_ids']:
            distance = state['contra'][i] + state['neutral'][i] / 2
            kernel = 1.0 - distance if distance <= 1 else 0.0
            numerator += float(weights[i]) * kernel
            denominator += float(weights[i])

        densities.append(numerator / denominator if denominator else None)
    return densities
