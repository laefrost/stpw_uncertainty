"""Kernel Language Entropy (KLE), adapted from the official lm-polygraph implementation
(``KernelLanguageEntropy``, https://arxiv.org/abs/2405.20003).

The official estimator is *sequence*-level. For one input it takes ``n`` sampled
answers, scores NLI between every ordered pair, and builds a weighted semantic
graph with weights ``w = (1, 0.5, 0)`` over (entailment, neutral, contradiction):

    E = P_ent + P_ent^T          # both directions summed, so E, C, N are in [0, 2]
    C = P_contra + P_contra^T
    N = 2 - E - C                # = P_neutral + P_neutral^T
    W = E + 0.5 * N
    L = D - W                    # D_ii = sum_j W_ij
    K = expm(-t * L)             # heat kernel of the semantic graph
    KLE = VNE(K) = -Tr(K log K)

Two answers that entail each other get a strong edge, contradicting ones no edge
at all, and neutral ones half an edge; the von Neumann entropy of the resulting
heat kernel then measures how much the answers spread over *distinct* meanings.
Unlike SE it is not a partition -- the graph keeps the graded relation.

Adaptation to this pipeline
---------------------------
Everything here is *per generation step*, as for the other reference metrics: the
alternatives of a step play the role of the sampled answers, and their texts are
the ones every NLI consumer in this project compares
(:func:`nli_texts.alternative_texts`). The graph, Laplacian and heat kernel are
the reference's. The entropy is taken of the heat kernel weighted by the step's
alternative probabilities (``D^{1/2} K D^{1/2}`` with ``D = diag(p)``), the same
weighting the VNE estimators of this project use; ``probs=None`` in
:func:`vn_entropy` gives the reference's uniform ``K / n``.

The diagonal of the semantic matrices is set to entailment instead of being
scored. That is not an approximation: ``L_ii = D_ii - W_ii = sum_{j != i} W_ij``,
so ``W``'s diagonal cancels out of the Laplacian exactly and KLE cannot depend on
it. It saves ``n`` self-pairs per step.

Cost
----
KLE is the most expensive NLI consumer here because it is the only one that needs
*all ordered pairs*: ``n * (n - 1)`` per step, where SE scores ``i < j`` only and
CCP / Semantic Density stay in the generated token's row. Inside a
``models.nli.NLI.pair_cache`` block it gets the pairs the estimators before it
already scored for free and pays for the rest.

``symmetrize='mirror'`` removes even those: it scores one direction per unordered
pair and mirrors it, i.e. ``E = 2 * P_ent(i, j)``, which is exactly the
symmetrization SE's ``all_pairs`` mode already makes for its labels. Every pair is
then one SE has scored and KLE costs no forward passes at all -- but it is an
approximation of the reference (entailment is directional), so it is not the
default.
"""

import numpy as np
import scipy.linalg

from contextlib import contextmanager, nullcontext

from uncertainty.nli_texts import alternative_texts
from uncertainty.semantic_classes import CONTRADICTION, ENTAILMENT


@contextmanager
def _null_track(stage, items=0):
    """No-op stand-in for StageTimer.track when timing is disabled."""
    yield


# --------------------------------------------------------------------------- #
#  The reference implementation's helpers
# --------------------------------------------------------------------------- #

def laplacian_matrix(weighted_graph):
    degrees = np.diag(np.sum(weighted_graph, axis=0))
    return degrees - weighted_graph


def heat_kernel(laplacian, t):
    return scipy.linalg.expm(-t * laplacian)


def normalize_kernel(K):
    EPS = 1e-12
    diagonal_values = np.sqrt(np.diag(K)) + EPS
    normalized_kernel = K / np.outer(diagonal_values, diagonal_values)
    return normalized_kernel


def scale_entropy(entropy, n_classes):
    max_entropy = -np.log(1.0 / n_classes)  # For a discrete distribution with num_classes
    scaled_entropy = entropy / max_entropy
    return scaled_entropy


def vn_entropy(K, normalize, scale, jitter, p = None):
    # The reference reads the spectrum with the *general* eigensolver even though
    # K = expm(-tL) is symmetric, so numpy hands back a complex array and the
    # .astype below drops an imaginary part that is float noise (~1e-17). That
    # raises one ComplexWarning per run; it is expected, not a symptom.
    if normalize and p is None:
        K = normalize_kernel(K) / K.shape[0]
    else: 
        p = np.array(p, dtype=np.float64)
        p = p / p.sum()
        K = normalize_kernel(K)
        D = np.diag(np.sqrt(p))
        K = D @ K @ D
    result = 0
    try:
        eigvs = np.linalg.eig(K + jitter * np.eye(K.shape[0])).eigenvalues.astype(np.float64)
    except AttributeError:
        eigvs = np.linalg.eig(K + jitter * np.eye(K.shape[0]))[0].astype(np.float64)
    for e in eigvs:
        if np.abs(e) > 1e-8:
            result -= e * np.log(e)
    if scale:
        result = scale_entropy(result, K.shape[0])
    return np.float64(result)


# --------------------------------------------------------------------------- #
#  Per-step adaptation
# --------------------------------------------------------------------------- #

def compute_kle_relations(seq_tokens, question, ellm, timer=None, stage_prefix='kle',
                          max_batch=4096, symmetrize='both_directions'):
    """Directed NLI probability matrices for every step's alternatives.

    Produces the per-step analogue of the reference's ``semantic_matrix_entail``
    / ``semantic_matrix_contra`` stats: ``P(entailment)`` and ``P(contradiction)``
    of the ordered pair (premise ``i``, hypothesis ``j``). Pairs are collected
    across all steps of the generation and requested in one batched call;
    identical (premise, hypothesis) inputs are scored once, and inside a
    ``models.nli.NLI.pair_cache`` block the ones another estimator already ran
    cost nothing (see the module docstring).

    Args:
        seq_tokens (list[dict]): per-step data from ``generate_subsequences``.
        question (str | None): prompt prefixed to the compared texts.
        ellm: NLI wrapper exposing ``check_probs_batch``.
        timer: optional ``utils.timing.StageTimer``.
        stage_prefix (str): namespace for this call's timing stages.
        symmetrize (str): ``'both_directions'`` (the reference: score ``(i, j)``
            and ``(j, i)``) or ``'mirror'`` (score ``i < j`` only and mirror it,
            which reuses SE's pairs exactly and costs no forward passes).

    Returns:
        list[dict]: one entry per step with the ``(n, n)`` float32 matrices
            ``'entail'`` and ``'contra'``. Their diagonal is the entailment
            one-hot, which is free and provably cancels in the Laplacian.
    """
    assert symmetrize in ('both_directions', 'mirror'), symmetrize

    _track = timer.track if timer is not None else _null_track
    stage = (lambda name: f'{stage_prefix}/{name}') if stage_prefix else (lambda name: name)

    steps_state = []
    batched_pairs = []
    pair_to_idx = {}

    # ---- phase 1: collect the ordered pairs of every step ----
    with _track(stage('nli/pair_build'), items=len(seq_tokens)):
        for step in seq_tokens:
            texts = alternative_texts(step, question)
            n = len(texts)
            mappings = []
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    if symmetrize == 'mirror' and j < i:
                        continue
                    pair_key = (texts[i], texts[j])
                    score_idx = pair_to_idx.get(pair_key)
                    if score_idx is None:
                        score_idx = len(batched_pairs)
                        batched_pairs.append(pair_key)
                        pair_to_idx[pair_key] = score_idx
                    mappings.append((i, j, score_idx))
            steps_state.append({'n': n, 'mappings': mappings})

    # ---- phase 2: score them ----
    scope = ellm.stage_scope(stage_prefix) if hasattr(ellm, 'stage_scope') else nullcontext()
    with _track(stage('nli/model'), items=len(batched_pairs)), scope:
        chunks = [ellm.check_probs_batch(batched_pairs[b:b + max_batch])
                  for b in range(0, len(batched_pairs), max_batch)]
    all_probs = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3), dtype=float)

    # ---- phase 3: lay the two relations out as matrices ----
    relations_across_steps = []
    with _track(stage('nli/relations'), items=len(steps_state)):
        for state in steps_state:
            n = state['n']
            entail = np.zeros((n, n), dtype=np.float32)
            contra = np.zeros((n, n), dtype=np.float32)
            np.fill_diagonal(entail, 1.0)
            for i, j, score_idx in state['mappings']:
                entail[i, j] = all_probs[score_idx, ENTAILMENT]
                contra[i, j] = all_probs[score_idx, CONTRADICTION]
                if symmetrize == 'mirror':
                    entail[j, i] = entail[i, j]
                    contra[j, i] = contra[i, j]
            relations_across_steps.append({'entail': entail, 'contra': contra})
    return relations_across_steps


def calc_kle(relations_across_steps, t=0.3, normalize=True, scale=True, jitter=0.0, probs = None):
    """KLE per step from the directed NLI probability matrices (``probs``: the per-step
    alternative probabilities the entropy is weighted by).

    The reference's ``__call__``, per step: sum the two directions, read the
    neutral mass off the complement, weight the semantic graph with
    ``(1, 0.5, 0)``, and take the von Neumann entropy of its heat kernel.

    Higher = more uncertain (it is an entropy), which is the same orientation the
    official estimator returns. A step with a single alternative has no graph and
    scores 0.0 -- the reference's ``scale_entropy`` would divide by
    ``-log(1/1) = 0`` there.

    Args:
        relations_across_steps (list[dict]): output of :func:`compute_kle_relations`.
        t (float): heat-kernel temperature; 0.3 is the value from the paper.
        normalize (bool): take the VNE of the normalized kernel.
        scale (bool): divide the entropy by ``-log(1/n)``.
        jitter (float): compute the VNE of ``K + jitter * I``.
    """
    kle = []
    for state, p in zip(relations_across_steps, probs):
        matrix_entail = np.asarray(state['entail'], dtype=np.float64)
        matrix_contra = np.asarray(state['contra'], dtype=np.float64)
        if matrix_entail.shape[0] <= 1:
            kle.append(0.0)
            continue

        matrix_entail = matrix_entail + matrix_entail.T
        matrix_contra = matrix_contra + matrix_contra.T

        matrix_neutral = 2 * np.ones(matrix_entail.shape) - matrix_entail - matrix_contra
        weighted_graph = matrix_entail + 0.5 * matrix_neutral

        laplacian = laplacian_matrix(weighted_graph)
        heat_kernel_score = heat_kernel(laplacian, t)
        kle.append(float(vn_entropy(heat_kernel_score, normalize, scale, jitter, p = p)))
    return kle
