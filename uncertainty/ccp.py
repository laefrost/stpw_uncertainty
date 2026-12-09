"""Claim-Conditioned Probability (CCP), adapted from the official implementation
(``ClaimConditionedProbabilityClaim`` and ``GreedyAlternativesNLICalculator`` of
lm-polygraph, https://arxiv.org/abs/2403.04696).

The official estimator works *per generated token*: the greedy token is compared
by NLI against each of its alternatives at that position -- and only against the
greedy token, never alternative-vs-alternative -- and

    CCP = P(entail) / (P(entail) + P(contra))

where ``P(entail)`` is the probability mass of the alternatives whose combined
(forward + backward) relation to the greedy token is entailment, and
``P(contra)`` the mass of those that contradict it. Alternatives that are
*neutral* to the greedy token express a different claim and drop out of both
sums, which is exactly what makes the quantity claim-*conditioned*. Functional
(stop)words carry no claim, so the official implementation labels every
alternative "entail" there, giving CCP = 1.

Which steps count as stop-word steps is ``--ccp_stopwords``. The default, ``vne``,
reads the step's function-word mask at the generated token
(:func:`generated_function_mask` over ``utils.token_types.build_token_type_masks``),
so CCP skips exactly the tokens the VNE kernel masking treats as function words.
:func:`nltk_stopword` is the official predicate: it compares the *raw* decoded
token against a lowercase-only list, so it never fires on a sentence-initial
``'The'``, on ``'It'`` / ``'He'``, or on the modals NLTK omits (``'would'``,
``'may'``, ``'also'``). :func:`reference_stopword` matches the shared
``utils.token_types.function_word_reference()`` set by string instead of by mask.

CCP needs ``2 * (n - 1)`` pairs per step against the generated token. It builds its
own pair set (:func:`compute_ccp_relations`), so its cost is the cost of its own
relations plus its own arithmetic. In ``fact_pref`` mode its texts are
character-identical to SE's (both come from :func:`nli_texts.alternative_texts`),
so inside a ``models.nli.NLI.pair_cache`` block the pairs SE already scored come
back from the cache; in ``no_context`` mode the texts are bare tokens and every
pair is scored here.
"""

import logging
import string

import numpy as np

from contextlib import contextmanager, nullcontext

from uncertainty.nli_texts import alternative_texts
from uncertainty.semantic_classes import (
    CONTRADICTION,
    ENTAILMENT,
    NEUTRAL,
    combine_nli,
)
from utils.token_types import function_word_reference, nltk_stopwords


@contextmanager
def _null_track(stage, items=0):
    """No-op stand-in for StageTimer.track when timing is disabled."""
    yield


_STRIP_CHARS = string.punctuation + " \n"
_MARKER_TABLE = str.maketrans({"\u2581": " ", "\u0120": " "})


def _stopwords():
    """NLTK's English stopword set -- see ``utils.token_types.nltk_stopwords``."""
    return nltk_stopwords()


def nltk_stopword(token_str):
    """The official predicate, verbatim: ``t in stopwords.words("english")``.

    Applied to the *raw* generated-token string, exactly as
    ``ClaimConditionedProbabilityClaim`` applies ``nltk_stopword`` to
    ``token_alternatives[0][0]``. No stripping, no lowercasing -- matching the
    reference matters more than catching a few extra function words.
    """
    return (token_str or "") in _stopwords()


def reference_stopword(token_str):
    """Membership in ``utils.token_types.function_word_reference()``.

    NOT the default -- ``--ccp_stopwords reference`` opts in.

    That set is NLTK's stopwords joined with the hand-curated ``FUNCTION_WORDS``,
    materialized in all three cases, so unlike :func:`nltk_stopword` it also
    catches sentence-initial ``'The'`` / ``'It'`` / ``'He'`` and the modals NLTK
    omits (``'would'``, ``'could'``, ``'may'``, ``'also'``). Tokenizer word-start
    markers and surrounding whitespace are stripped first -- a decode()'d Mistral
    token carries neither, but a byte-level BPE one would arrive as ``' the'`` and
    silently never match. Case and punctuation are left alone, so this stays a
    strict superset of the official predicate rather than :func:`is_stopword`.

    It fires on more steps than :func:`nltk_stopword`, which is a deviation from the
    reference implementation -- hence the opt-in.
    """
    stripped = (token_str or "").translate(_MARKER_TABLE).strip()
    return bool(stripped) and stripped in function_word_reference()


def is_stopword(token_str):
    """Normalized variant: strips tokenizer markers/punctuation and lowercases.

    NOT the default -- pass it as ``stopword_fn`` to opt in. It fires on strictly
    more tokens than :func:`nltk_stopword` (punctuation, capitalized function
    words at sentence starts), which deviates from the reference implementation.
    """
    stripped = (token_str or "").replace("\u2581", " ").replace("\u0120", " ").strip(_STRIP_CHARS).strip()
    if not stripped:
        return True
    return stripped.lower() in _stopwords()


def _strip(text):
    """Official ``GreedyAlternativesNLICalculator._strip``."""
    return (text or "").replace("▁", " ").replace("Ġ", " ").strip(_STRIP_CHARS)


def _step_texts(step, question, nli_context):
    """Texts compared by NLI for one step, aligned with the alternative ordering.

    * ``no_context``: the bare alternative tokens (official default) -- NLI sees
      only the two candidate words.
    * ``fact_pref``: the generated prefix followed by the candidate token, i.e.
      the same question-prefixed last sentence SE and VNE use, which is the
      sequence-level analogue of the official "claim prefix" mode.
    """
    if nli_context == 'no_context':
        tokens = step.get('alternative_tokens_str')
        if not tokens:
            raise KeyError("nli_context='no_context' needs 'alternative_tokens_str' on the step; "
                           "use nli_context='fact_pref' for datasets without token strings.")
        return [_strip(t) for t in tokens]

    return alternative_texts(step, question)


def compute_ccp_relations(seq_tokens, question, ellm, chosen_ids, nli_context='no_context',
                          timer=None, stage_prefix='ccp', stopword_fn=nltk_stopword,
                          max_batch=4096, stopword_steps=None):
    """NLI relation of every alternative to the generated token, per step.

    Mirrors ``GreedyAlternativesNLICalculator`` / its ``FactPref`` variant: only
    pairs involving the generated ("greedy") alternative are scored, in both
    directions, and the two directions are merged with
    :func:`semantic_classes.combine_nli`. Pairs are collected across all steps of
    the generation first and scored in one batched pass, and identical
    (premise, hypothesis) inputs are scored once.

    Args:
        seq_tokens (list[dict]): per-step data from ``generate_subsequences``.
        question (str | None): prompt prefixed to the texts in 'fact_pref' mode.
        ellm: NLI wrapper exposing ``check_implication_batch``.
        chosen_ids (list[int]): index of the generated alternative in each step.
        nli_context (str): 'fact_pref' or 'no_context' (see :func:`_step_texts`).
        timer: optional ``utils.timing.StageTimer``.
        stage_prefix (str): namespace for this call's timing stages, so CCP's NLI
            cost is recorded separately from SE's.
        stopword_fn (callable): ``token_str -> bool``; steps whose generated token
            is a stopword are skipped entirely (no NLI, CCP = 1). Defaults to
            :func:`nltk_stopword`, the paper-faithful predicate;
            :func:`reference_stopword` matches the shared function-word reference
            set instead and :func:`is_stopword` normalizes and swallows punctuation.
        stopword_steps (list[bool] | None): per step, whether the generated token is
            a function word -- when given it replaces ``stopword_fn``. The pipeline
            passes the VNE token-type mask at the generated index here
            (``--ccp_stopwords vne``, the default), so CCP's skip uses the same rule
            and list as the VNE kernel masking.

    Returns:
        list[dict]: one entry per step with keys
            ``'relations'`` (list[int] per alternative, combined label vs. the
            generated token; ``ENTAILMENT`` at the generated index itself),
            ``'stopword'`` (bool) and ``'chosen_idx'`` (int).
    """
    assert nli_context in ('no_context', 'fact_pref'), nli_context

    _track = timer.track if timer is not None else _null_track
    stage = (lambda name: f'{stage_prefix}/{name}') if stage_prefix else (lambda name: name)

    steps_state = []
    batched_pairs = []
    pair_to_idx = {}

    # ---- phase 1: collect the generated-vs-alternative pairs of every step ----
    with _track(stage('nli/pair_build'), items=len(seq_tokens)):
        for pos, (step, chosen_idx) in enumerate(zip(seq_tokens, chosen_ids)):
            texts = _step_texts(step, question, nli_context)
            n = len(texts)
            token_strs = step.get('alternative_tokens_str')
            chosen_token = token_strs[chosen_idx] if token_strs else texts[chosen_idx]

            if stopword_steps is not None:
                is_stop = bool(stopword_steps[pos])
            elif stopword_fn is None:
                raise ValueError('compute_ccp_relations needs stopword_fn or stopword_steps')
            else:
                is_stop = bool(stopword_fn(chosen_token))
            if is_stop:
                steps_state.append({'n': n, 'chosen_idx': chosen_idx, 'stopword': True,
                                    'mappings': []})
                continue

            chosen_text = texts[chosen_idx]
            mappings = []
            for i, text in enumerate(texts):
                if i == chosen_idx:
                    # Official: index 0 is unconditionally "entail".
                    continue
                # A duplicate of the generated token is NOT short-circuited: the
                # official builds its NLI queue over every alternative and lets
                # the model label the pair (it only dedups identical model
                # inputs, which the pair cache below does too).
                directions = []
                for premise, hypothesis in ((chosen_text, text), (text, chosen_text)):
                    pair_key = (premise, hypothesis)
                    score_idx = pair_to_idx.get(pair_key)
                    if score_idx is None:
                        score_idx = len(batched_pairs)
                        batched_pairs.append(pair_key)
                        pair_to_idx[pair_key] = score_idx
                    directions.append(score_idx)
                mappings.append({'i': i, 'forward': directions[0], 'backward': directions[1]})

            steps_state.append({'n': n, 'chosen_idx': chosen_idx, 'stopword': False,
                                'mappings': mappings})

    # ---- phase 2: score them ----
    all_scores = []
    scope = ellm.stage_scope(stage_prefix) if hasattr(ellm, 'stage_scope') else nullcontext()
    with _track(stage('nli/model'), items=len(batched_pairs)), scope:
        for b in range(0, len(batched_pairs), max_batch):
            scores, _ = ellm.check_implication_batch(batched_pairs[b:b + max_batch])
            all_scores.extend(scores)

    # ---- phase 3: combine the two directions per alternative ----
    relations_across_steps = []
    with _track(stage('nli/relations'), items=len(steps_state)):
        for state in steps_state:
            relations = [ENTAILMENT] * state['n']
            if not state['stopword']:
                for mapping in state['mappings']:
                    relations[mapping['i']] = combine_nli(all_scores[mapping['forward']],
                                                          all_scores[mapping['backward']])
            relations_across_steps.append({'relations': relations,
                                           'stopword': state['stopword'],
                                           'chosen_idx': state['chosen_idx']})
    return relations_across_steps


def calc_ccp(relations_across_steps, probs_across_steps):
    """CCP per step from the generated-token relations and alternative probabilities.

    ``P(entail) / (P(entail) + P(contra))`` over the alternatives of the step,
    with neutral alternatives excluded from both sums and stopword steps fixed at
    1.0. Returns ``None`` for a step whose entail+contra mass is zero (only
    possible if the generated alternative itself has zero probability).

    Note the official estimator reports ``-prod(CCP)`` over the tokens of a claim;
    this pipeline keeps the per-step values and aggregates downstream, matching
    how the entropies are stored; the product over a claim's tokens reproduces the
    official claim-level reduction.
    """
    ccps = []
    for state, probs in zip(relations_across_steps, probs_across_steps):
        if state['stopword']:
            ccps.append(1.0)
            continue
        relations = state['relations']
        entail_mass = sum(p for r, p in zip(relations, probs) if r == ENTAILMENT)
        contra_mass = sum(p for r, p in zip(relations, probs) if r == CONTRADICTION)
        total = entail_mass + contra_mass
        ccps.append(entail_mass / total if total else None)
    return ccps


def ccp_relation_counts(relations_across_steps):
    """Per-step ``(n_entail, n_neutral, n_contra)`` counts, for diagnostics."""
    counts = []
    for state in relations_across_steps:
        relations = state['relations']
        counts.append((sum(r == ENTAILMENT for r in relations),
                       sum(r == NEUTRAL for r in relations),
                       sum(r == CONTRADICTION for r in relations)))
    return counts


def generated_function_mask(chosen_ids, function_masks, n_steps):
    """Per step: is the *generated* token a function word?

    Reads the step's function-word mask (``utils.token_types.build_token_type_masks``)
    at the generated index; ``False`` where the step has no mask or the generated token
    is not among the alternatives. This is ``stopword_steps`` of
    :func:`compute_ccp_relations` under ``--ccp_stopwords vne``.
    """
    out = np.zeros(n_steps, dtype=bool)
    for s_index in range(min(n_steps, len(chosen_ids))):
        chosen = chosen_ids[s_index]
        if chosen is None or function_masks is None or s_index >= len(function_masks):
            continue
        mask = function_masks[s_index]
        if mask is not None and chosen < len(mask):
            out[s_index] = bool(mask[chosen])
    return out
