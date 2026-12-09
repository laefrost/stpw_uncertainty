"""Semantic entropy (SE) over a step's alternatives, and the NLI-derived classes it reads.

Adapted from https://github.com/jlko/semantic_uncertainty and extended to two levels:
*meaning* classes (mutually entailing alternatives) and coarser *attribute* classes
(entailing or contradicting alternatives), so that ``H(M) - H(C)`` is SE's
attribute-conditional counterpart of the VNE quantity.
"""
import logging

import numpy as np
from contextlib import contextmanager, nullcontext

from uncertainty.nli_texts import alternative_texts, last_sentence


@contextmanager
def _null_track(stage, items=0):
    """No-op stand-in for StageTimer.track when timing is disabled."""
    yield


# Adapted from: https://github.com/jlko/semantic_uncertainty
def logsumexp_by_id(semantic_ids, probs):
    """
    Aggregate probabilities by semantic ID.

    Groups samples by their semantic cluster assignment and sums the
    probabilities within each cluster, normalizing by the total probability
    mass across all clusters.

    Args:
        semantic_ids (list[int]): Per-sample semantic cluster IDs. Must be
            contiguous integers starting from 0 (i.e. [0, 1, ..., K-1]).
        probs (array-like): Per-sample probability values, shape (N,).

    Returns:
        list[float]: Normalized probability mass for each unique semantic ID.
    """
    unique_ids = sorted(list(set(semantic_ids)))
    assert unique_ids == list(range(len(unique_ids)))
    probs_per_semantic_id = []
    sum_clusters_probs = np.sum(probs)
    for uid in unique_ids:
        id_indices = [pos for pos, x in enumerate(semantic_ids) if x == uid]
        id_prob = [probs[i] for i in id_indices]
        sum_token_prob = np.sum(id_prob)
        
        prob_norm = sum_token_prob / sum_clusters_probs
        probs_per_semantic_id.append(prob_norm)

    return probs_per_semantic_id

# Adapted from: https://github.com/jlko/semantic_uncertainty
def predictive_entropy_rao(probs):
    n = len(probs)
    if len(probs) == 1: 
        return 0
    log_vals = np.where(
            probs == 0,
            np.zeros_like(probs),
            np.log(probs)
        )
    entropy = - np.sum(probs * log_vals)
    return entropy #/ np.log(n)

def compute_se_across_subsequences(cluster_ids_across_steps, probs, topics): 
    entropies_meaning = []
    entropies_attribute = []
    entropies_cond = []

    for ids, probs_step, topic in zip(cluster_ids_across_steps, probs, topics): 
        # k = len(probs_step)
        # probs_step = [1/k] * k 
        semantic_ids = ids['cluster_ids']
        topic_ids = topic['topic_ids']

        probs_per_semantic_id = logsumexp_by_id(semantic_ids, probs=probs_step)
        probs_per_attribute_id = logsumexp_by_id(topic_ids, probs=probs_step)

        entropy_meaning = predictive_entropy_rao(probs_per_semantic_id)
        entropies_meaning.append(entropy_meaning)

        entropy_attribute = predictive_entropy_rao(probs_per_attribute_id)
        entropies_attribute.append(entropy_attribute)

        cond_entropy = entropy_meaning - entropy_attribute
        entropies_cond.append(cond_entropy)

    # 'joint' is reported as the meaning entropy. That identity is exact only when
    # the attribute partition coarsens the meaning one, which holds by construction in
    # generate_semantic_subsequence_ids(mode='representatives') but NOT in the
    # default 'all_pairs' mode, where the two levels come from independent sweeps.
    # There H(attribute) can exceed H(meaning), so entropies_cond can be negative --
    # that is the previous, published behaviour and is kept deliberately.
    entropies_joint = entropies_meaning
    return entropies_meaning, entropies_attribute, entropies_cond, entropies_joint

def _prepare_steps(seq_tokens, question, tokenizer):
    """Decode each step's alternatives into the texts the NLI model compares.

    Shared by both clustering modes so they only differ in *how* the relations
    are turned into classes, never in what is compared.
    """
    states = []
    for step in seq_tokens:
        if tokenizer is None:
            current_sequence = step['current_seq']
        else:
            current_sequence = tokenizer.decode(step['current_seq'])
        # Built by nli_texts (question + the last sentence of every alternative).
        decoded_seqs = alternative_texts(step, question)
        current_sequence = last_sentence(current_sequence)
        if question is not None:
            current_sequence = question + ' ' + current_sequence

        probs = step.get('alternative_token_probs', None)

        if len(set(zip(decoded_seqs, probs))) == 1:
            states.append({'trivial': True, 'n': len(decoded_seqs), 'probs': probs})
            continue

        states.append({
            'trivial': False,
            'texts': decoded_seqs,
            'n': len(decoded_seqs),
            'probs': probs,
            'current_seq_index': decoded_seqs.index(current_sequence) if current_sequence in decoded_seqs else None,
        })
    return states


def _assemble(states, class_ids):
    """Turn per-step (meaning_ids, attribute_ids) into this module's return tuple."""
    cluster_ids_across_steps, topic_ids_across_steps, probs_across_steps = [], [], []
    current_cluster_ids_across_steps, current_topic_ids_across_steps = [], []
    topic_matrix_across_steps = []

    for state, ids in zip(states, class_ids):
        probs = state['probs']
        if state['trivial']:
            cluster_ids = [0] * state['n']
            topic_ids = [0] * state['n']
            current_cluster_id = current_topic_id = 0
        else:
            cluster_ids, topic_ids = ids
            assert -1 not in cluster_ids
            assert -1 not in topic_ids
            i = state['current_seq_index']
            current_cluster_id = cluster_ids[i] if i is not None else None
            current_topic_id = topic_ids[i] if i is not None else None

        cluster_ids_across_steps.append({'cluster_ids': cluster_ids})
        topic_ids_across_steps.append({'topic_ids': topic_ids})

        arr = np.array(topic_ids)
        topic_matrix = (arr[:, None] == arr[None, :]).astype(int)
        topic_matrix[arr == -1, :] = 0
        topic_matrix[:, arr == -1] = 0
        np.fill_diagonal(topic_matrix, 1)

        topic_matrix_across_steps.append(topic_matrix)
        probs_across_steps.append(probs)
        current_topic_ids_across_steps.append({'topic_id': current_topic_id})
        current_cluster_ids_across_steps.append({'cluster_id': current_cluster_id})

    return (cluster_ids_across_steps, topic_ids_across_steps, probs_across_steps,
            current_cluster_ids_across_steps, current_topic_ids_across_steps,
            topic_matrix_across_steps)


def enforce_transitive_closure(score_matrix):
    """Propagate entailment/contradiction chains through the relation matrix.

    Restored verbatim from revision ``7ca330f``, where it ran on every step's score
    matrix; it was commented out in ``4273106`` ("added timing function").

    Enabling it makes the partition markedly coarser: ``entails + entails ->
    entails`` merges meaning classes, and every other known chain resolves to
    ``contradicts``, which merges *attribute* classes because those group "entails or
    contradicts". On the bios run the stored artifacts built with it show ~2.55
    meaning / ~1.45 attribute classes per step against ~4.06 / ~3.14 without, and score
    materially better (SE H(m|c) token-level AUROC 0.623 vs 0.564).

    Cost: up to ``max_iterations`` sweeps of an O(n^2) pass per step (vectorized
    over the innermost index), on top of the NLI call itself.
    """
    n = score_matrix.shape[0]
    entails, contradicts, neutral = 2, 0, 1

    changed = True
    iterations = 0
    max_iterations = 100

    while changed and iterations < max_iterations:
        changed = False
        iterations += 1

        for i in range(n):
            row_i = score_matrix[i]  # view: in-place writes update score_matrix
            for j in range(n):
                if i == j:
                    continue

                rel_ij = row_i[j]
                if rel_ij == neutral:
                    continue

                # Vectorize over k: score_matrix[j, k] is stable across this
                # whole i-pass (updates only ever touch row/col i), and the
                # update for one k never depends on the update for another k,
                # so batching them via numpy is exactly equivalent to doing
                # them one at a time in the original loop order.
                rel_jk = score_matrix[j]
                known_jk = rel_jk != neutral
                known_jk[i] = False
                known_jk[j] = False

                still_neutral = row_i == neutral
                to_update = known_jk & still_neutral
                if not to_update.any():
                    continue

                # entails + entails = entails; every other known combination
                # (entails+contradicts, contradicts+entails, contradicts+contradicts)
                # = contradicts.
                expected = np.where((rel_ij == entails) & (rel_jk == entails),
                                        entails, contradicts)

                idx = np.nonzero(to_update)[0]
                row_i[idx] = expected[idx]
                score_matrix[idx, i] = expected[idx]
                changed = True

    return score_matrix


def _cluster_all_pairs(states, ellm, track, stage, stage_prefix, max_batch,
                       transitive_closure=False):
    """Previous ('all_pairs') construction, preserved exactly.

    * One NLI call per *unordered* pair, its label written to both cells of the
      matrix (entailment is directional, so this symmetrization is an
      approximation -- but it is the behaviour the published numbers were
      produced with).
    * Meaning ids: sweep ``i``, claiming every later ``j`` that the matrix says
      ``i`` entails, overwriting any id ``j`` already had.
    * Attribute ids: independent sweep over *all* pairs with "entails or
      contradicts", skipping already-assigned ``j``.

    The attribute sweep seeing every pair is the part that matters empirically: a
    contradiction between two non-representative alternatives still merges their
    attribute class, which the representative-based mode never observes.
    """
    ENTAIL, NEUTRAL, CONTRA = 2, 1, 0
    batched_pairs, pair_to_idx = [], {}

    with track(stage('nli/pair_build'), items=len(states)):
        for pos, state in enumerate(states):
            if state['trivial']:
                continue
            texts = state['texts']
            n = state['n']
            matrix = np.full((n, n), np.nan)
            np.fill_diagonal(matrix, ENTAIL)
            mappings = []
            for i, a in enumerate(texts):
                for j in range(i + 1, n):
                    b = texts[j]
                    if a == b:
                        matrix[i, j] = matrix[j, i] = ENTAIL
                        continue
                    if a in b or b in a:
                        matrix[i, j] = matrix[j, i] = NEUTRAL
                        continue
                    key = (a, b)
                    idx = pair_to_idx.get(key)
                    if idx is None:
                        idx = len(batched_pairs)
                        batched_pairs.append(key)
                        pair_to_idx[key] = idx
                    mappings.append((i, j, idx))
            state['matrix'] = matrix
            state['mappings'] = mappings

    all_scores = []
    scope = ellm.stage_scope(stage_prefix) if hasattr(ellm, 'stage_scope') else nullcontext()
    with track(stage('nli/model'), items=len(batched_pairs)), scope:
        for b in range(0, len(batched_pairs), max_batch):
            scores, _ = ellm.check_implication_batch(batched_pairs[b:b + max_batch])
            all_scores.extend(scores)

    class_ids = []
    with track(stage('nli/classes'), items=len(states)):
        for state in states:
            if state['trivial']:
                class_ids.append(None)
                continue
            matrix = state['matrix']
            for i, j, idx in state['mappings']:
                matrix[i, j] = matrix[j, i] = all_scores[idx]
            assert not np.isnan(matrix).any()

            if transitive_closure:
                matrix = enforce_transitive_closure(matrix)

            n = state['n']
            cluster_ids, topic_ids = [-1] * n, [-1] * n
            next_id = next_topic_id = 0
            for i in range(n):
                if cluster_ids[i] == -1:
                    cluster_ids[i] = next_id
                    for j in range(i + 1, n):
                        if matrix[i, j] == ENTAIL:
                            cluster_ids[j] = next_id
                    next_id += 1
                if topic_ids[i] == -1:
                    topic_ids[i] = next_topic_id
                    for j in range(i + 1, n):
                        if topic_ids[j] == -1 and matrix[i, j] in (CONTRA, ENTAIL):
                            topic_ids[j] = next_topic_id
                    next_topic_id += 1
            class_ids.append((cluster_ids, topic_ids))
    return class_ids


def _cluster_representatives(states, ellm, track, stage, stage_prefix, max_batch):
    """Official ('representatives') construction: see SemanticClassesCalculator.

    Alternative ``i`` is compared only against the *representative* of each
    existing class, in both directions, and joins the first class it mutually
    entails; attribute classes are then a coarsening built over those
    representatives. Item ``i`` of every step is placed in the same round, so the
    model still sees large batches while only the comparisons the algorithm
    consults get scored.
    """
    from uncertainty.semantic_classes import (
        ENTAILMENT, NEUTRAL, attribute_classes_over_representatives, is_same_meaning)

    active = [s for s in states if not s['trivial']]
    for state in active:
        state['sample_to_class'] = [0] + [-1] * (state['n'] - 1)
        state['reps'] = [0]
        state['labels'] = {}
    label_cache = {}

    def resolve(state, a, b):
        if (a, b) in state['labels']:
            return state['labels'][(a, b)]
        ta, tb = state['texts'][a], state['texts'][b]
        if ta == tb:
            return ENTAILMENT
        if ta in tb or tb in ta:
            return NEUTRAL
        return label_cache.get((ta, tb))

    max_n = max((s['n'] for s in active), default=0)
    for i in range(1, max_n):
        queue, queue_index, requests = [], {}, []
        with track(stage('nli/classes'), items=len(active)):
            for state in active:
                if i >= state['n']:
                    continue
                for rep in state['reps']:
                    for a, b in ((rep, i), (i, rep)):
                        label = resolve(state, a, b)
                        if label is not None:
                            state['labels'][(a, b)] = label
                            continue
                        key = (state['texts'][a], state['texts'][b])
                        idx = queue_index.get(key)
                        if idx is None:
                            idx = len(queue)
                            queue.append(key)
                            queue_index[key] = idx
                        requests.append((state, (a, b), idx))

        if queue:
            scores = []
            scope = ellm.stage_scope(stage_prefix) if hasattr(ellm, 'stage_scope') else nullcontext()
            with track(stage('nli/model'), items=len(queue)), scope:
                for b in range(0, len(queue), max_batch):
                    batch_scores, _ = ellm.check_implication_batch(queue[b:b + max_batch])
                    scores.extend(batch_scores)
            for key, score in zip(queue, scores):
                label_cache[key] = score
            for state, cell, idx in requests:
                state['labels'][cell] = scores[idx]

        with track(stage('nli/classes'), items=len(active)):
            for state in active:
                if i >= state['n']:
                    continue
                for class_id, rep in enumerate(state['reps']):
                    if is_same_meaning(state['labels'][(rep, i)], state['labels'][(i, rep)]):
                        state['sample_to_class'][i] = class_id
                        break
                else:
                    state['sample_to_class'][i] = len(state['reps'])
                    state['reps'].append(i)

    class_ids = []
    with track(stage('nli/classes'), items=len(states)):
        for state in states:
            if state['trivial']:
                class_ids.append(None)
                continue
            cluster_ids = state['sample_to_class']
            topic_ids = attribute_classes_over_representatives(
                cluster_ids, state['reps'],
                lambda a, b: (state['labels'][(a, b)], state['labels'][(b, a)]))
            class_ids.append((cluster_ids, topic_ids))
    return class_ids


def generate_semantic_subsequence_ids(seq_tokens, question, ellm, tokenizer = None, timer = None,
                                      stage_prefix = 'se', mode = 'all_pairs',
                                      transitive_closure = False):
    """
    Assign semantic cluster IDs and topic IDs to alternative subsequences at each
    generation step using an NLI model.

    For each step the alternatives' last sentences (question-prefixed) are
    compared by NLI -- 2 = entailment, 1 = neutral, 0 = contradiction, with
    identical texts short-circuited to entailment and substring pairs to neutral
    -- and then partitioned into *meaning* classes (mutually entailing) and
    coarser *attribute*/topic classes (entailing or contradicting).

    Two constructions are available; they differ only in how the relations become
    classes, and they measurably differ in quality:

    ``mode='all_pairs'`` (default)
        The construction this project's results were produced with: one NLI call
        per unordered pair with the label symmetrized, meaning ids by a sweep
        that lets a later ``i`` reclaim an already-assigned ``j``, and attribute ids
        by an independent sweep over **all** pairs. On the bios run this scores
        H(m|c) AUROC 0.564 at token level (cluster-derived CCP 0.554).

    ``mode='representatives'``
        Faithful to the official ``SemanticClassesCalculator`` (lm-polygraph):
        strict *bidirectional* entailment
        against class representatives only, each alternative assigned exactly
        once, and attribute classes built as a provable coarsening of the meaning
        classes. Cleaner, cheaper (~64% of the pairs), and non-negative
        conditional entropy by construction -- but on the bios run it scores
        H(m|c) AUROC 0.497 (cluster-derived CCP 0.488). The likely cause is the
        attribute level: "entails or contradicts" is not an equivalence relation, so
        restricting it to meaning representatives never sees a contradiction
        between two non-representative alternatives (attribute classes 2.28/step vs
        3.14 in ``all_pairs``).

    Args:
        seq_tokens (list[dict]): per-step data with
            'alternative_sequence_question_decoded' and 'alternative_token_probs'.
        question (str | None): prompt prefixed to the compared texts.
        ellm: NLI wrapper exposing ``check_implication_batch``.
        tokenizer: used to decode ``current_seq`` when it holds token ids.
        timer: optional ``utils.timing.StageTimer``.
        stage_prefix (str): namespace for this call's timing stages, so SE's
            clustering is timed independently of any other NLI consumer.
        mode (str): ``'all_pairs'`` or ``'representatives'`` (see above).
        transitive_closure (bool): ``'all_pairs'`` only -- propagate relation
            chains through each step's matrix before partitioning (see
            :func:`enforce_transitive_closure`). This was active in revisions
            ``caf3de1`` / ``7ca330f`` and disabled in ``4273106``; the stored
            artifacts built with it score better (SE H(m|c) 0.623 vs 0.564 on
            the bios run), at the cost of an extra O(n^2) sweep per step.

    Returns:
        tuple: (cluster_ids_across_steps, topic_ids_across_steps,
                probs_across_steps, current_cluster_ids_across_steps,
                current_topic_ids_across_steps, topic_matrix_across_steps)
    """
    assert mode in ('all_pairs', 'representatives'), mode

    # Largest slice handed to the NLI model in one call; the model batches
    # internally, this only bounds peak memory for the tokenized inputs.
    MAX_BATCH = 4096

    track = timer.track if timer is not None else _null_track
    stage = (lambda name: f'{stage_prefix}/{name}') if stage_prefix else (lambda name: name)

    with track(stage('nli/pair_build'), items=len(seq_tokens)):
        states = _prepare_steps(seq_tokens, question, tokenizer)

    if mode == 'all_pairs':
        class_ids = _cluster_all_pairs(states, ellm, track, stage, stage_prefix, MAX_BATCH,
                                       transitive_closure=transitive_closure)
    else:
        if transitive_closure:
            logging.warning("transitive_closure is ignored by mode='representatives', "
                            "which never materializes a full relation matrix.")
        class_ids = _cluster_representatives(states, ellm, track, stage, stage_prefix, MAX_BATCH)
    return _assemble(states, class_ids)
