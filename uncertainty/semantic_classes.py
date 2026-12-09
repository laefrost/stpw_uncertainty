"""General semantic-class construction over a pairwise NLI relation matrix.

Port of the official lm-polygraph ``SemanticClassesCalculator``,
generalized so the same greedy partitioning
serves both levels of this project's hierarchy:

* **meaning classes** -- two alternatives share a class when they *mutually*
  entail each other (the official criterion:
  ``is_entailment[i, j] and is_entailment[j, i]``).
* **attribute classes**   -- two alternatives share a class when they entail *or*
  contradict each other, i.e. they talk about the same thing and merely differ
  in whether they affirm it. Here the two directions are merged with
  :func:`combine_nli` (the rule the official CCP estimator uses) before the
  criterion is applied.

Two properties of the official algorithm matter and are preserved here:

1. A hypothesis is only ever compared against the *representative* (first
   member) of each existing class, and it joins the first class that accepts it.
   The previous in-repo clustering instead swept ``i`` over all ``j > i`` and
   overwrote already-assigned ids, so an alternative's class could depend on
   assignments made after it.
2. Each item is assigned exactly once and never reassigned.

Relation labels use this repo's NLI coding (see ``models.nli.NLI``):
``2 = entailment``, ``1 = neutral``, ``0 = contradiction``.
"""

import numpy as np

ENTAILMENT = 2
NEUTRAL = 1
CONTRADICTION = 0


def combine_nli(forward, backward):
    """Combine the two directed NLI labels ``NLI(a, b)`` and ``NLI(b, a)`` into one.

    Port of ``ClaimConditionedProbabilityClaim._combine_nli``: agreeing labels
    pass through, an entail/contra disagreement collapses to neutral, and a
    single non-neutral label wins over neutral.
    """
    if forward == backward:
        return forward
    if forward in (ENTAILMENT, CONTRADICTION) and backward in (ENTAILMENT, CONTRADICTION):
        return NEUTRAL
    for label in (ENTAILMENT, CONTRADICTION):
        if label in (forward, backward):
            return label
    return NEUTRAL


def combined_relation_matrix(relations):
    """Symmetrize a directed relation matrix with :func:`combine_nli`.

    Args:
        relations (np.ndarray): (n, n) directed labels, ``relations[i, j]`` being
            the label of the pair (premise ``i``, hypothesis ``j``).

    Returns:
        np.ndarray: (n, n) symmetric label matrix.
    """
    relations = np.asarray(relations)
    n = relations.shape[0]
    combined = np.empty((n, n), dtype=int)
    for i in range(n):
        combined[i, i] = ENTAILMENT
        for j in range(i + 1, n):
            label = combine_nli(int(relations[i, j]), int(relations[j, i]))
            combined[i, j] = label
            combined[j, i] = label
    return combined


def is_same_meaning(forward, backward):
    """Meaning criterion: *strict* mutual entailment, as in the official code.

    Deliberately stricter than :func:`combine_nli`, which would let a one-sided
    entailment ("Paris" entails "France" but not the reverse) merge two meanings.
    """
    return forward == ENTAILMENT and backward == ENTAILMENT


def is_same_attribute(forward, backward):
    """Attribute criterion: the merged relation entails *or* contradicts.

    Merging with :func:`combine_nli` first means a relation asserted in only one
    direction still counts, while an entail/contra conflict does not.
    """
    return combine_nli(forward, backward) in (ENTAILMENT, CONTRADICTION)


def build_semantic_classes(n, is_related):
    """Greedy representative-based partition of ``n`` items.

    Mirrors ``SemanticClassesCalculator.get_classes``: item 0 opens class 0;
    every later item joins the first existing class whose representative it is
    related to, or opens a new class.

    Args:
        n (int): number of items.
        is_related (callable): ``is_related(representative_idx, item_idx) -> bool``.

    Returns:
        tuple[list[int], list[list[int]]]: ``(sample_to_class, class_to_sample)`` --
        the class id of each item, and the member indices of each class (the
        first entry of each list is that class's representative).
    """
    sample_to_class = [-1] * n
    class_to_sample = []
    for i in range(n):
        for class_id, members in enumerate(class_to_sample):
            if is_related(members[0], i):
                members.append(i)
                sample_to_class[i] = class_id
                break
        else:
            sample_to_class[i] = len(class_to_sample)
            class_to_sample.append([i])
    return sample_to_class, class_to_sample


def meaning_classes(relations):
    """Meaning classes from a dense directed label matrix (see :func:`is_same_meaning`)."""
    relations = np.asarray(relations)
    n = relations.shape[0]
    return build_semantic_classes(
        n, lambda rep, i: is_same_meaning(relations[rep, i], relations[i, rep]))


def nested_semantic_classes(relations, combined=None):
    """Meaning classes plus an attribute partition that is guaranteed to coarsen them.

    Meaning classes come from :func:`meaning_classes` (strict mutual entailment).
    The attribute level then runs :func:`build_semantic_classes` over the
    *meaning-class representatives* with an "entails or contradicts" criterion --
    evaluated on the :func:`combine_nli`-merged label, so a relation asserted in
    only one direction still counts and an entail/contra conflict does not -- and
    lifts the result back to the individual alternatives. Because whole meaning
    classes are merged, every meaning class lands inside exactly one attribute class,
    so ``H(meaning) >= H(attribute)`` holds by construction and
    ``H(meaning) - H(attribute)`` is a genuine ``H(meaning | attribute)``. The previous
    implementation built the two levels with independent sweeps, which did not
    guarantee this.

    Args:
        relations (np.ndarray): (n, n) directed NLI labels.
        combined (np.ndarray | None): precomputed symmetric labels; derived from
            ``relations`` when omitted.

    Returns:
        tuple[list[int], list[int], list[list[int]]]: ``(meaning_ids, attribute_ids,
        meaning_class_to_sample)``.
    """
    combined = combined_relation_matrix(relations) if combined is None else np.asarray(combined)
    meaning_ids, meaning_members = meaning_classes(relations)

    representatives = [members[0] for members in meaning_members]
    attribute_ids = attribute_classes_over_representatives(
        meaning_ids, representatives,
        lambda a, b: (combined[a, b], combined[b, a]))
    return meaning_ids, attribute_ids, meaning_members


def attribute_classes_over_representatives(meaning_ids, representatives, label_pair):
    """Lift an attribute partition of the meaning representatives back onto all items.

    Args:
        meaning_ids (list[int]): meaning class of each item (creation-ordered ids).
        representatives (list[int]): item index representing each meaning class.
        label_pair (callable): ``(a, b) -> (label(a, b), label(b, a))`` for two
            *item* indices. Only representative pairs are ever queried, which is
            what lets the caller score nothing beyond them.

    Returns:
        list[int]: attribute class of each item.
    """
    attribute_of_meaning, _ = build_semantic_classes(
        len(representatives),
        lambda rep, i: is_same_attribute(*label_pair(representatives[rep], representatives[i])),
    )
    return [attribute_of_meaning[m] for m in meaning_ids]


def class_indicator_matrix(class_ids):
    """(n, n) 0/1 matrix marking pairs that share a class (diagonal always 1)."""
    ids = np.asarray(class_ids)
    if ids.size == 0:
        return np.zeros((0, 0), dtype=int)
    matrix = (ids[:, None] == ids[None, :]).astype(int)
    matrix[ids == -1, :] = 0
    matrix[:, ids == -1] = 0
    np.fill_diagonal(matrix, 1)
    return matrix
