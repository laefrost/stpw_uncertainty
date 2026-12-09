"""Function-word masking of the *baseline* estimators, applied during quantification.

The targeted VNE configs treat a step's function-word alternatives inside the kernel
(``uncertainty.vne.kernel_with_token_type_masks``): under ``'low'`` a function-word
alternative gets the kernel value ``low`` to every other alternative, in *both* the meaning
and the attribute kernel -- it is a point of its own, apart from everything. This module gives
the baselines the same statement about the same alternatives -- the per-step masks of
``utils.token_types.build_token_type_masks`` -- each read through the relation that baseline
actually consumes. ``None`` (``--function_masking none`` / unset) leaves every baseline as
published; in particular CCP keeps its stop-word skip, which is part of its definition.

The mapping, pair by pair (``fw`` = function-word alternative):

=================  ==============================  ====================================
baseline           what it reads                   ``'low'``
=================  ==============================  ====================================
SE (4 entropies)   meaning + attribute partitions  each fw its own class, on both sides
CCP                label of alt vs. generated      fw-anything: NEUTRAL (excluded)
Semantic Density   kernel k_i of alt to gen.       fw-anything: k = 0
KLE                graph weight W_ij               fw-anything: W = 0
TokenSAR           log p(generated) * relevance    fw generated: relevance = low
neg. log-prob      p(generated)                    unchanged
entropy            --                              unchanged
=================  ==============================  ====================================

CCP reads both sides (same attribute -> denominator, same meaning -> numerator), so the attribute
``low`` of a function-word pair is ``NEUTRAL`` there: excluded from both sums, which is what
its own stop-word rule does to a whole step. Semantic Density and KLE see the meaning side
only: a function word is a *different* meaning. The generated token's probability has no
alternatives to relate, so the negative log-probability is unchanged; TokenSAR has one more
input, the relevance of each generated token to the answer, and a generated function word's
relevance is set to the kernel's ``low`` (:data:`RELEVANCE_LOW`) before the normalisation,
so its score is as good as zero. The token entropy is left alone.

Everything here is arithmetic over relations the NLI pass already produced, so a run under
any mode reuses the cached relations of an unmasked run (``--reuse_nli_clusters``) and the
NLI model is not touched.
"""

import numpy as np

from uncertainty.semantic_classes import NEUTRAL

#: The modes the baselines can be masked in. ``'equidistant'`` is a VNE-only geometry (it
#: places the function words on the circumsphere of the content embeddings), so it has no
#: baseline reading and is not offered here.
BASELINE_FUNCTION_MODES = ('low',)


def parse_function_masking(text):
    """``'none'`` / ``None`` -> ``None`` (as published); ``'low'`` -> itself."""
    if text is None:
        return None
    mode = str(text).strip().lower()
    if mode in ('none', ''):
        return None
    if mode not in BASELINE_FUNCTION_MODES:
        raise ValueError(f"function masking must be 'none' or one of {BASELINE_FUNCTION_MODES}, "
                         f"got {text!r}")
    return mode


def parse_function_masking_modes(values):
    """``--function_masking`` as the list of modes a run scores: ``None`` / unset -> ``[None]``
    (as published); one string -> ``[parse_function_masking(it)]``; several (``'none low'``,
    or comma-joined) -> each parsed, duplicates dropped, order kept. The first is the run's
    mode (it fills the usual record keys), the others are scored into per-mode twins."""
    if values is None:
        return [None]
    if isinstance(values, str):
        values = [values]
    modes = []
    for value in values:
        for text in str(value).split(','):
            if not text.strip():
                continue
            mode = parse_function_masking(text)
            if mode not in modes:
                modes.append(mode)
    return modes or [None]


def mode_label(mode):
    """A mode as it is written into record keys and file names: ``None`` -> ``'none'``."""
    return 'none' if mode is None else mode


def _check_mode(mode):
    if mode not in BASELINE_FUNCTION_MODES:
        raise ValueError(f"mode must be one of {BASELINE_FUNCTION_MODES}, got {mode!r}")


def _step_mask(function_masks, s_index, n):
    """The step's function-word mask as a bool array of length ``n``, or ``None`` when the
    step has none (no ``alternative_tokens_str``) or no alternative is a function word."""
    if function_masks is None or s_index >= len(function_masks):
        return None
    mask = function_masks[s_index]
    if mask is None:
        return None
    mask = np.asarray(mask, dtype=bool)
    if mask.shape[0] != n:
        raise ValueError(f'step {s_index}: function mask has {mask.shape[0]} entries for '
                         f'{n} alternatives')
    return mask if mask.any() else None


# --- SE: the two NLI partitions ------------------------------------------------------

def mask_partition(ids, function_mask, mode):
    """One partition (contiguous class ids over a step's alternatives) with the
    function-word alternatives taken out of their NLI classes, each into a class of its
    own. The content alternatives keep their classes; the result is relabelled
    contiguously (``se.logsumexp_by_id`` needs it)."""
    _check_mode(mode)
    ids = [int(c) for c in ids]
    if function_mask is None:
        return ids
    fw = np.asarray(function_mask, dtype=bool)
    base = max(ids, default=-1) + 1
    raw = [base + i if fw[i] else c for i, c in enumerate(ids)]
    remap = {v: k for k, v in enumerate(sorted(set(raw)))}
    return [remap[v] for v in raw]


def mask_se_partitions(cluster_ids_across_steps, topic_ids_across_steps, function_masks, mode):
    """SE's inputs under the mask: ``(cluster_ids_across_steps, topic_ids_across_steps)`` in
    the shapes ``se.generate_semantic_subsequence_ids`` returns them (per-step
    ``{'cluster_ids': [...]}`` / ``{'topic_ids': [...]}``), both partitions masked by
    :func:`mask_partition`."""
    _check_mode(mode)
    clusters, topics = [], []
    for s_index, (ids, topic) in enumerate(zip(cluster_ids_across_steps, topic_ids_across_steps)):
        n = len(ids['cluster_ids'])
        fw = _step_mask(function_masks, s_index, n)
        clusters.append({**ids, 'cluster_ids': mask_partition(ids['cluster_ids'], fw, mode)})
        topics.append({**topic, 'topic_ids': mask_partition(topic['topic_ids'], fw, mode)})
    return clusters, topics


# --- CCP: the label of every alternative against the generated token -------------------

def mask_ccp_relations(relations_across_steps, function_masks, mode):
    """CCP's per-step relations (``ccp.compute_ccp_relations``) under the mask. A pair
    with a function word on either side is a different attribute -- ``NEUTRAL``, out of both
    sums. The ``stopword`` flag (CCP's own skip) is kept."""
    _check_mode(mode)
    out = []
    for s_index, state in enumerate(relations_across_steps):
        relations = [int(r) for r in state['relations']]
        chosen = state['chosen_idx']
        fw = _step_mask(function_masks, s_index, len(relations))
        if fw is not None:
            for i in range(len(relations)):
                if i == chosen or not (fw[i] or fw[chosen]):
                    continue
                relations[i] = NEUTRAL
        out.append({**state, 'relations': relations})
    return out


# --- Semantic Density: the soft kernel of every alternative to the generated token ------

def mask_semantic_density_relations(relations_across_steps, function_masks, mode):
    """Semantic Density's per-step relations
    (``semantic_density.compute_semantic_density_relations``) under the mask. The
    estimator's kernel is ``k = 1 - (P_contra + P_neutral / 2)``; a pair with a function
    word on either side gets ``k = 0`` (``P_contra = 1``). The deduplicated index set and
    the generated index are untouched."""
    _check_mode(mode)
    out = []
    for s_index, state in enumerate(relations_across_steps):
        contra = np.array(state['contra'], dtype=float)
        neutral = np.array(state['neutral'], dtype=float)
        chosen = state['chosen_idx']
        fw = _step_mask(function_masks, s_index, contra.shape[0])
        if fw is not None:
            for i in state['unique_ids']:
                if i == chosen or not (fw[i] or fw[chosen]):
                    continue
                contra[i] = 1.0
                neutral[i] = 0.0
        out.append({**state, 'contra': contra, 'neutral': neutral})
    return out


# --- KLE: the directed entailment / contradiction matrices of the semantic graph --------

def mask_kle_relations(relations_across_steps, function_masks, mode):
    """KLE's per-step matrices (``kernel_language_entropy.compute_kle_relations``) under the
    mask. ``calc_kle`` builds ``W = E + 0.5 N`` with ``E = P_ent + P_ent^T`` and
    ``N = 2 - E - C``; a pair with a function word on either side gets ``P_ent = 0,
    P_contra = 1`` in both directions (``W = 0``, no edge). The diagonal is left as it is
    (it cancels in the Laplacian)."""
    _check_mode(mode)
    out = []
    for s_index, state in enumerate(relations_across_steps):
        entail = np.array(state['entail'], dtype=np.float32)
        contra = np.array(state['contra'], dtype=np.float32)
        n = entail.shape[0]
        fw = _step_mask(function_masks, s_index, n)
        if fw is not None:
            for i in np.flatnonzero(fw):
                for j in range(n):
                    if j == i:
                        continue
                    entail[i, j] = entail[j, i] = 0.0
                    contra[i, j] = contra[j, i] = 1.0
        out.append({**state, 'entail': entail, 'contra': contra})
    return out


# --- TokenSAR: the relevance of every generated token -----------------------------------

#: The relevance a generated function word gets under ``'low'`` -- the ``low`` the kernel
#: masking writes into the function-word block (``vne.kernel_with_token_type_masks``).
RELEVANCE_LOW = 0.001


def mask_token_similarities(token_similarity, generated_function, mode, low=RELEVANCE_LOW):
    """TokenSAR's ``token_similarity`` stat under the mask. The estimator forms the
    relevance ``R_t = 1 - similarity`` and normalises it over the answer; a generated
    function word (``generated_function``, see ``ccp.generated_function_mask``) gets
    ``R_t = low`` (similarity ``1 - low``), so after the normalisation its share of the
    answer's relevance -- and its score -- is as good as zero."""
    _check_mode(mode)
    sims = np.array(token_similarity, dtype=float)
    fw = np.asarray(generated_function, dtype=bool)
    n = min(len(sims), len(fw))
    sims[:n][fw[:n]] = 1.0 - low
    return sims
