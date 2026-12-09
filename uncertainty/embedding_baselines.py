"""KLE, Semantic Density and CCP re-read from the run's sentence encoders.

Why
---
CCP, Semantic Density and KLE are defined over an NLI cross-encoder while the VNE
configs read sentence encoders, so a gap between the two families could be the model
rather than the estimator. This module gives each baseline the *same* input the VNE
meaning side gets -- the step's meaning kernel ``K_M`` under one of the run's meaning
kernels, with the same token-type masks (``vne.kernel_with_token_type_masks``) -- and,
where the estimator needs an attribute relation, the attribute kernel ``K_C`` over the attribute
encoder's embeddings. Nothing about the estimators' arithmetic changes: the per-step
scores come from the reference heat-kernel entropy, ``calc_semantic_density`` and
``calc_ccp`` themselves, fed relations derived from kernels instead of NLI outputs.

What each baseline reads (``K`` entries are similarities in ``[0, 1]``; a cosine kernel
is clipped at 0 for the two soft estimators):

* **KLE** -- the semantic graph's edge weights. The reference builds ``W = E + 0.5 N``
  with ``E = P_ent + P_ent^T`` in ``[0, 2]``; here ``W = 2 K_M`` (:data:`KLE_EDGE_SCALE`),
  which is exactly the graph of ``P_ent = K_M`` and ``P_contra = 1 - K_M`` (no neutral
  mass), so the reference's heat-kernel temperature keeps its meaning. The rest is the
  reference's ``expm(-tL)`` and the probability-weighted von Neumann entropy, as
  ``calc_kle`` computes it.
* **Semantic Density** -- the kernel ``k_i`` of each alternative to the generated one:
  ``k_i = K_M[chosen, i]`` (the reference's ``1 - (P_contra + P_neutral / 2)``), with the
  same dedup and weights as the NLI estimator (``calc_semantic_density``).
* **CCP** -- the label of each alternative against the generated one, pairwise as in the
  paper: ``ENTAILMENT`` when ``K_M[chosen, i]`` clears the meaning threshold (same
  meaning), else ``CONTRADICTION`` when ``K_C[chosen, i]`` clears the attribute threshold
  (same attribute, other value), else ``NEUTRAL`` (another attribute, out of both sums). The
  official stop-word skip is kept (``stopword_steps``), as for the NLI CCP.

The two thresholds of CCP -- where "same meaning" and "same attribute" begin -- are chosen
on a file of labelled sentence pairs (``sentence1`` / ``sentence2`` / ``score`` in -1 =
contradiction, 0 = neutral, 1 = entailment; the finetuning test split has this format).
The candidates are ``mean + k * std`` of the pairs the cut should keep together
(:data:`DEFAULT_STD_OFFSETS`): the meaning cut is centred on the entailment pairs under
each meaning kernel, the attribute cut on the within-attribute pairs (entailment and
contradiction) under the attribute kernel. The best-separating candidate wins
(:func:`select_threshold`, :func:`calibrate_thresholds`). ``compute_uncertainty.py``
encodes the pairs with the run's encoders and hands the similarities in; either cut can
be pinned by flag instead.

Masking
-------
``mode=None`` is the raw kernel; ``'low'`` / ``'equidistant'`` write the token-type
blocks (numbers, punctuation, function words) into ``K_M`` and ``K_C`` exactly as the
targeted VNE configs do. A function-word pair is then ``low`` under ``'low'``: KLE edge
~0, Semantic Density kernel ~0, CCP neutral. With ``restrict_function_kernel`` the
function-word rows are never read, so they may arrive unembedded (NaN), as they do in
the pipeline when the encoder skips them; the raw kernel needs every row.

Naming
------
One score per (baseline, meaning kernel, mode), stored under :func:`column_name` --
``kle_rbf5_targeted-low_embedding``, ``ccp_cos_embedding`` -- in the record's
``embedding_baselines`` dict.
"""

import json
import logging

import numpy as np

from sklearn.metrics.pairwise import cosine_similarity, rbf_kernel

from uncertainty.ccp import calc_ccp
from uncertainty.kernel_language_entropy import heat_kernel, laplacian_matrix, vn_entropy
from uncertainty.semantic_classes import CONTRADICTION, ENTAILMENT, NEUTRAL
from uncertainty.semantic_density import calc_semantic_density
from uncertainty.vne import FUNCTION_MODES, kernel_with_token_type_masks

#: The baselines this module can score from the embeddings, in the order they are reported.
BASELINES = ('kle', 'semantic_density', 'ccp')
#: ``W = KLE_EDGE_SCALE * K_M``: the reference's semantic graph has ``E = P_ent + P_ent^T`` in
#: ``[0, 2]``, and a kernel in ``[0, 1]`` is put on that scale so ``--kle_t`` means the same.
KLE_EDGE_SCALE = 2.0
#: How a threshold candidate is judged on the calibration pairs (:func:`classification_score`).
CRITERIA = ('balanced_accuracy', 'accuracy', 'f1')
DEFAULT_CRITERION = 'balanced_accuracy'
#: The threshold candidates, as multiples of the calibration group's standard deviation
#: around its mean.
DEFAULT_STD_OFFSETS = (1.0, 0.5, 0.0, -0.5, -1.0)
#: Shapes of the attribute cut's candidates (:func:`threshold_grid`).
ATTRIBUTE_GRIDS = ('scalar', 'band')
#: Calibration scores counted as "same" for each cut: the meaning cut is the entailment
#: pairs; the attribute cut the within-attribute pairs (an attribute entails or contradicts its pair).
MEANING_POSITIVE = (1,)
ATTRIBUTE_POSITIVE = (-1, 1)


# --------------------------------------------------------------------------- #
#  Kernels and names
# --------------------------------------------------------------------------- #
def kernel_for(gamma):
    """The VNE kernel of a grid entry: cosine for ``None``, else RBF of width ``gamma``."""
    if gamma is None:
        return lambda x, y: cosine_similarity(x, y)
    return lambda x, y: rbf_kernel(x, y, gamma=gamma)


def kernel_label(gamma):
    """``'cos'`` / ``'rbf5'`` -- the kernel part of a stage name (``metric_specs.metric_stage_name``)."""
    return 'cos' if gamma is None else f'rbf{gamma}'


def parse_baselines(values):
    """``--emb_baselines`` -> the list of baselines to score (``[]`` for off / ``'none'``).

    Accepts the names of :data:`BASELINES`, ``'all'``, ``'none'``, in one list or comma-joined.
    """
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    names = [v.strip().lower() for value in values for v in str(value).split(',') if v.strip()]
    if not names or 'none' in names:
        if len(names) > 1:
            raise ValueError(f"--emb_baselines: 'none' cannot be combined with {names}")
        return []
    if 'all' in names:
        return list(BASELINES)
    unknown = [n for n in names if n not in BASELINES]
    if unknown:
        raise ValueError(f"--emb_baselines: unknown baseline(s) {unknown}; expected "
                         f"{list(BASELINES)}, 'all' or 'none'")
    return [b for b in BASELINES if b in names]


def column_name(baseline, gamma, mode=None):
    """The record key of one (baseline, kernel, function-word mode):
    ``kle_rbf5_targeted-low_embedding``, ``semantic_density_cos_embedding``."""
    if baseline not in BASELINES:
        raise ValueError(f"baseline must be one of {BASELINES}, got {baseline!r}")
    parts = [baseline, kernel_label(gamma)]
    if mode is not None:
        parts.append(f'targeted-{mode}')
    parts.append('embedding')
    return '_'.join(parts)


def masked_kernel(Y, kernel, role, mode, number_mask=None, function_mask=None,
                  punctuation_mask=None, restrict_function_kernel=True):
    """One step's kernel in ``role`` (``'meaning'`` / ``'attribute'``) under the function-word
    ``mode``: the raw kernel for ``None``, else the VNE kernel masking (numbers, punctuation
    and the function-word block of that mode). Every entry must be finite: a NaN means a row
    the encoder skipped is being read, which only the raw kernel can do."""
    Y = np.asarray(Y)
    if mode is None:
        if not np.isfinite(Y).all():
            raise ValueError(f"the raw {role} kernel reads every alternative, but "
                             f"{int((~np.isfinite(Y).all(axis=1)).sum())} of {Y.shape[0]} have no "
                             f"embedding (the encoder skipped them); the raw kernel needs every "
                             f"alternative encoded, a masked mode never reads the function-word rows.")
        K = np.asarray(kernel(Y, Y), dtype=np.float64)
    else:
        if mode not in FUNCTION_MODES:
            raise ValueError(f"mode must be None or one of {FUNCTION_MODES}, got {mode!r}")
        K = kernel_with_token_type_masks(Y, kernel, role, number_mask, function_mask,
                                         punctuation_mask, function_mode=mode,
                                         restrict_function_kernel=restrict_function_kernel)
    if not np.isfinite(K).all():
        raise ValueError(f"the {role} kernel has non-finite entries: an alternative without an "
                         f"embedding is being read (the raw kernel needs every alternative "
                         f"encoded; a masked mode never reads the function-word rows).")
    return K


def same_relation(values, threshold):
    """Is a similarity on the "same" side of a cut: ``values > threshold`` for a scalar,
    outside the strict band for a ``(lower, upper)`` pair (``<= lower`` or ``>= upper``)."""
    values = np.asarray(values, dtype=np.float64)
    if isinstance(threshold, (tuple, list, np.ndarray)):
        lower, upper = float(threshold[0]), float(threshold[1])
        return (values <= lower) | (values >= upper)
    return values > float(threshold)


# --------------------------------------------------------------------------- #
#  The estimators over kernels
# --------------------------------------------------------------------------- #
def kle_from_kernels(kernels, probs, t=0.3, edge_scale=KLE_EDGE_SCALE, normalize=True,
                     scale=True, jitter=0.0):
    """KLE per step with the semantic graph ``W = edge_scale * K`` (see the module docstring).

    The reference's ``calc_kle`` from here on: Laplacian, heat kernel ``expm(-tL)``,
    probability-weighted von Neumann entropy scaled by ``log n``. ``K`` is symmetrised and
    clipped to ``[0, 1]`` (a raw cosine can be negative; a negative edge is not a graph). A step
    with one alternative scores ``0.0``.
    """
    out = []
    for K, p in zip(kernels, probs):
        K = np.asarray(K, dtype=np.float64)
        if K.shape[0] <= 1:
            out.append(0.0)
            continue
        W = edge_scale * np.clip(0.5 * (K + K.T), 0.0, 1.0)
        np.fill_diagonal(W, edge_scale)      # cancels in the Laplacian, as in the reference
        H = heat_kernel(laplacian_matrix(W), t)
        out.append(float(vn_entropy(H, normalize, scale, jitter, p=p)))
    return out


def semantic_density_relations_from_kernels(kernels, texts_across_steps, chosen_ids):
    """Semantic Density's per-step relations from the meaning kernels, in the shape
    ``compute_semantic_density_relations`` returns: ``k_i = K[chosen, i]`` is written as
    ``P_contra = 1 - k_i, P_neutral = 0`` so ``calc_semantic_density`` reads it back as ``k_i``.
    ``texts_across_steps`` (the sentences the encoder saw) drive the reference's dedup."""
    out = []
    for K, texts, chosen in zip(kernels, texts_across_steps, chosen_ids):
        K = np.asarray(K, dtype=np.float64)
        n = K.shape[0]
        seen = set()
        unique_ids = []
        for i, text in enumerate(texts):
            if i == chosen or text in seen:
                continue
            seen.add(text)
            unique_ids.append(i)
        contra = 1.0 - np.clip(K[chosen], 0.0, 1.0)
        contra[chosen] = 0.0
        out.append({'contra': contra, 'neutral': np.zeros(n, dtype=float),
                    'unique_ids': unique_ids, 'chosen_idx': int(chosen)})
    return out


def ccp_relations_from_kernels(meaning_kernels, attribute_kernels, chosen_ids, tau_meaning, tau_attribute,
                               stopword_steps=None):
    """CCP's per-step relations from the two kernels, in the shape ``compute_ccp_relations``
    returns (``calc_ccp`` reads them): every alternative is labelled against the generated one
    alone -- ``ENTAILMENT`` above the meaning threshold, else ``CONTRADICTION`` above the attribute
    threshold, else ``NEUTRAL``. A stop-word step (``stopword_steps[s]``) keeps the official skip:
    no relation, CCP = 1."""
    out = []
    for s, (K_M, K_C, chosen) in enumerate(zip(meaning_kernels, attribute_kernels, chosen_ids)):
        K_M = np.asarray(K_M, dtype=np.float64)
        n = K_M.shape[0]
        is_stop = bool(stopword_steps[s]) if stopword_steps is not None else False
        relations = [ENTAILMENT] * n
        if not is_stop:
            same_meaning = same_relation(K_M[chosen], tau_meaning)
            same_attribute = same_relation(np.asarray(K_C, dtype=np.float64)[chosen], tau_attribute)
            for i in range(n):
                if i == chosen:
                    continue
                if same_meaning[i]:
                    relations[i] = ENTAILMENT
                elif same_attribute[i]:
                    relations[i] = CONTRADICTION
                else:
                    relations[i] = NEUTRAL
        out.append({'relations': relations, 'stopword': is_stop, 'chosen_idx': int(chosen)})
    return out


# --------------------------------------------------------------------------- #
#  Calibration pairs -> threshold candidates
# --------------------------------------------------------------------------- #
def load_calibration_pairs(path):
    """``(sentence1, sentence2, scores)`` of a JSON-lines pair file (one object per line with
    ``sentence1`` / ``sentence2`` / ``score``; the finetuning splits have this format)."""
    first, second, scores = [], [], []
    with open(path, encoding='utf-8') as f:
        for number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            # 'premise' / 'hypothesis' name the sentence columns too (finetuning.data).
            a = row.get('sentence1', row.get('premise'))
            b = row.get('sentence2', row.get('hypothesis'))
            if a is None or b is None or 'score' not in row:
                raise ValueError(f"calibration set '{path}', line {number}: it needs "
                                 f"sentence1 / sentence2 / score, got {sorted(row)}.")
            first.append(a)
            second.append(b)
            scores.append(row['score'])
    if not scores:
        raise ValueError(f"calibration set '{path}' holds no pairs.")
    return first, second, np.asarray(scores)


def pair_similarities(ems1, ems2, gamma=None):
    """Row-wise similarity of paired embeddings under a kernel (cosine for ``None``, else
    RBF of width ``gamma``): the diagonal of the cross-kernel, without building it.

    A threshold is a number compared against kernel values, so the calibration pairs are
    measured under the kernel the threshold will be applied to.
    """
    a = np.asarray(ems1, dtype=np.float64)
    b = np.asarray(ems2, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f'calibration pairs must line up: {a.shape} vs {b.shape}.')
    if gamma is None:
        a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
        b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
        return np.sum(a * b, axis=1)
    diff = a - b
    return np.exp(-float(gamma) * np.sum(diff * diff, axis=1))


#: Calibration score -> the pairs it selects. ``within`` is the union the scalar attribute grid
#: is centred on (an attribute entails or contradicts its pair, so both are "same attribute").
_GROUPS = {'within': (-1, 1), 'contradiction': (-1,), 'neutral': (0,), 'entailment': (1,)}


def group_stats(similarities, scores):
    """``{group: {'sim': mean, 'std': std, 'n': count}}`` over the calibration pairs; an
    empty group has ``n=0`` and NaN moments."""
    sims = np.asarray(similarities, dtype=np.float64)
    scores = np.asarray(scores)
    stats = {}
    for name, wanted in _GROUPS.items():
        group = sims[np.isin(scores, wanted)]
        if group.size == 0:
            stats[name] = {'sim': float('nan'), 'std': float('nan'), 'n': 0}
        else:
            stats[name] = {'sim': float(group.mean()), 'std': float(group.std()),
                           'n': int(group.size)}
    return stats


def offset_label(offset):
    """The name of one candidate: ``'sim'``, ``'sim+0.5std'``, ``'sim-1std'``."""
    k = round(float(offset), 6)
    if k == 0:
        return 'sim'
    return f"sim{'+' if k > 0 else '-'}{abs(k):g}std"


def meaning_threshold_grid(similarities, scores, offsets=DEFAULT_STD_OFFSETS):
    """``([(label, threshold), ...], stats)``: the entailment mean ``+ k * std`` per offset."""
    stats = group_stats(similarities, scores)['entailment']
    if stats['n'] == 0:
        raise ValueError(
            "the calibration set holds no entailment pairs (score 1), so a meaning "
            "threshold cannot be derived from it: that group is what 'the same meaning' "
            "is calibrated on.")
    grid = [(offset_label(k), float(stats['sim'] + float(k) * stats['std'])) for k in offsets]
    return grid, stats


def threshold_grid(similarities, scores, mode='scalar', offsets=DEFAULT_STD_OFFSETS):
    """``(grid, stats)`` for the attribute cut.

    ``mode='scalar'``: the within-attribute mean ``+ k * std``. ``mode='band'``: a
    ``(lower, upper)`` band, read as "not the same attribute if the similarity falls strictly
    inside"; it starts at the contradiction and entailment means and each end moves outwards
    by ``k`` of its own group's standard deviation. A group the mode needs but the
    calibration set does not contain is a ``ValueError``.
    """
    stats = group_stats(similarities, scores)
    if mode == 'scalar':
        needed = ['within']
    elif mode == 'band':
        needed = ['contradiction', 'entailment']
    else:
        raise ValueError(f"mode must be one of {ATTRIBUTE_GRIDS}, got {mode!r}.")

    empty = [name for name in needed if stats[name]['n'] == 0]
    if empty:
        raise ValueError(
            f"the calibration set holds no {' or '.join(empty)} pairs, so a {mode} "
            f"threshold grid cannot be derived from it. Scores seen: "
            f"{sorted(np.unique(np.asarray(scores)).tolist())}; expected -1 "
            f"(contradiction), 0 (neutral), 1 (entailment).")

    if mode == 'scalar':
        sim, std = float(stats['within']['sim']), float(stats['within']['std'])
        grid = [(offset_label(k), sim + float(k) * std) for k in offsets]
    else:
        lower, lower_std = float(stats['contradiction']['sim']), float(stats['contradiction']['std'])
        upper, upper_std = float(stats['entailment']['sim']), float(stats['entailment']['std'])
        grid = [(offset_label(k), (lower - float(k) * lower_std, upper + float(k) * upper_std))
                for k in offsets]
    return grid, stats


# --------------------------------------------------------------------------- #
#  Threshold selection on the calibration pairs
# --------------------------------------------------------------------------- #
def classification_score(predicted, truth, criterion=DEFAULT_CRITERION):
    """How well a yes/no prediction matches the truth: ``balanced_accuracy`` (mean of the true
    positive and true negative rates), ``accuracy`` or ``f1`` of the positive class."""
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}, got {criterion!r}")
    predicted = np.asarray(predicted, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    tp = int(np.sum(predicted & truth))
    tn = int(np.sum(~predicted & ~truth))
    fp = int(np.sum(predicted & ~truth))
    fn = int(np.sum(~predicted & truth))
    tpr = tp / (tp + fn) if tp + fn else float('nan')
    tnr = tn / (tn + fp) if tn + fp else float('nan')
    if criterion == 'balanced_accuracy':
        value = 0.5 * (tpr + tnr)
    elif criterion == 'accuracy':
        value = (tp + tn) / max(tp + tn + fp + fn, 1)
    else:
        value = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float('nan')
    return {'value': float(value), 'tpr': tpr, 'tnr': tnr, 'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn}


def select_threshold(grid, similarities, scores, positive, criterion=DEFAULT_CRITERION):
    """The grid point that best separates the ``positive`` calibration pairs from the rest.

    ``grid`` is ``[(label, threshold), ...]``; every candidate is scored by
    :func:`classification_score` of ``same_relation(similarities, threshold)`` against
    ``score in positive`` and the best one wins, a tie going to the entry labelled ``'sim'``
    (the group mean) and otherwise to the earlier entry. A *degenerate* candidate -- one that
    calls every pair the same, or none -- is ranked last whatever its score, and a best
    candidate that does not beat 0.5 is logged as a warning: the cut is then a formality, the
    kernel does not order the pairs the way the estimator assumes.

    Returns ``(threshold, label, table)`` with ``table`` one row per candidate
    (``label, threshold, value, tpr, tnr, ...``) in grid order, each with its ``'rank'``.
    """
    sims = np.asarray(similarities, dtype=np.float64)
    truth = np.isin(np.asarray(scores), list(positive))
    if not truth.any() or truth.all():
        raise ValueError("the calibration set needs pairs on both sides of the cut: scores "
                         f"{sorted(np.unique(np.asarray(scores)).tolist())}, positive {list(positive)}")
    rows = []
    for order, (label, threshold) in enumerate(grid):
        predicted = same_relation(sims, threshold)
        stats = classification_score(predicted, truth, criterion)
        # A cut that puts every pair on one side (nothing / everything is "the same") is not
        # a separation, whatever its score (balanced accuracy 0.5 exactly): never chosen
        # while any other candidate exists.
        degenerate = bool(predicted.all() or not predicted.any())
        rows.append({'label': label, 'threshold': threshold, 'order': order,
                     'degenerate': degenerate, **stats})
    ranked = sorted(rows, key=lambda r: (r['degenerate'],
                                         -(r['value'] if np.isfinite(r['value']) else -np.inf),
                                         r['label'] != 'sim', r['order']))
    for rank, row in enumerate(ranked):
        row['rank'] = rank
    best = ranked[0]
    if best['degenerate'] or not best['value'] > 0.5:
        logging.warning(
            f"embedding-baseline threshold: no grid point separates the pairs (best {criterion} "
            f"{best['value']:.3f} at {best['label']}; <= 0.5 means the 'same' pairs are not the "
            f"more similar ones under this kernel). The cut is kept, but the CCP built on it "
            f"is not informative -- check the encoder the calibration pairs are encoded with.")
    return best['threshold'], best['label'], sorted(rows, key=lambda r: r['order'])


def calibrate_thresholds(meaning_similarities, attribute_similarities, scores, grid_mode='scalar',
                         offsets=DEFAULT_STD_OFFSETS, criterion=DEFAULT_CRITERION,
                         attribute_override=None, meaning_override=None):
    """The two cuts of the embedding CCP from the calibration pairs' similarities.

    ``meaning_similarities`` is ``{gamma: per-pair similarity under that meaning kernel}``
    (:func:`pair_similarities`), ``attribute_similarities`` the per-pair similarity under the
    attribute kernel, ``scores`` the pairs' labels (-1 / 0 / 1). The meaning candidates are the
    entailment mean ``+ k * std`` under each gamma, the attribute candidates
    :func:`threshold_grid` in ``grid_mode``; each cut is the best candidate by ``criterion``
    (:func:`select_threshold`). An override pins a cut without looking at the pairs
    (``--emb_baseline_attribute_threshold`` / ``--emb_baseline_meaning_threshold``).

    Returns ``{'attribute': {'threshold', 'label', 'table'}, 'meaning': {gamma: {...}},
    'criterion', 'offsets'}``; an overridden cut has ``label='override'`` and no table.
    """
    offsets = tuple(float(k) for k in offsets)
    out = {'attribute': None, 'meaning': {}, 'criterion': criterion, 'offsets': offsets}
    scores = np.asarray(scores)
    if attribute_override is not None:
        out['attribute'] = {'threshold': attribute_override, 'label': 'override', 'table': None}
    elif attribute_similarities is not None:
        grid, _ = threshold_grid(attribute_similarities, scores, mode=grid_mode, offsets=offsets)
        threshold, label, table = select_threshold(grid, attribute_similarities, scores,
                                                   ATTRIBUTE_POSITIVE, criterion)
        out['attribute'] = {'threshold': threshold, 'label': label, 'table': table}
    for gamma, sims in (meaning_similarities or {}).items():
        if meaning_override is not None:
            out['meaning'][gamma] = {'threshold': float(meaning_override), 'label': 'override',
                                     'table': None}
            continue
        grid, _ = meaning_threshold_grid(sims, scores, offsets=offsets)
        threshold, label, table = select_threshold(grid, sims, scores, MEANING_POSITIVE, criterion)
        out['meaning'][gamma] = {'threshold': threshold, 'label': label, 'table': table}
    return out


def parse_attribute_threshold(text):
    """``--emb_baseline_attribute_threshold``: ``'0.7'`` -> ``0.7``, ``'0.3,0.8'`` -> ``(0.3, 0.8)``."""
    if text is None:
        return None
    parts = [float(t) for t in str(text).split(',') if t.strip()]
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return (parts[0], parts[1])
    raise ValueError(f"--emb_baseline_attribute_threshold takes one value or 'lower,upper', got {text!r}")


def format_calibration(calibration):
    """The calibration as a few log lines: the chosen cut per kernel and every candidate's score."""
    lines = []

    def _text(threshold):
        if isinstance(threshold, (tuple, list, np.ndarray)):
            return f"({threshold[0]:.4f}, {threshold[1]:.4f})"
        return f'{float(threshold):.4f}'

    def _table(entry, kernel):
        if entry is None:
            return
        lines.append(f"  {kernel:<12} -> {_text(entry['threshold'])} [{entry['label']}]")
        for row in entry.get('table') or []:
            lines.append(f"      {row['label']:<12} {_text(row['threshold']):<18} "
                         f"{calibration['criterion']}={row['value']:.4f}  "
                         f"tpr={row['tpr']:.3f} tnr={row['tnr']:.3f}"
                         + ('  (degenerate: one side only)' if row.get('degenerate') else ''))

    lines.append(f"Embedding-baseline thresholds (best {calibration['criterion']} over "
                 f"sim + k*std, k in {list(calibration['offsets'])}):")
    lines.append('  attribute cut (within-attribute vs neutral pairs, attribute kernel):')
    _table(calibration['attribute'], 'attribute')
    lines.append('  meaning cut (entailment vs other pairs, per meaning kernel):')
    for gamma, entry in calibration['meaning'].items():
        _table(entry, kernel_label(gamma))
    return '\n'.join(lines)


# --------------------------------------------------------------------------- #
#  One generation
# --------------------------------------------------------------------------- #
def compute_embedding_baselines(ems_meaning, ems_attribute, attribute_kernel, probs, chosen_ids,
                                step_texts, gammas, mode, baselines=BASELINES,
                                attribute_threshold=None, meaning_thresholds=None,
                                number_masks=None, function_masks=None, punctuation_masks=None,
                                restrict_function_kernel=True, kle_t=0.3,
                                kle_edge_scale=KLE_EDGE_SCALE, sd_weights=None,
                                stopword_steps=None):
    """Score the embedding baselines of one generation.

    Parameters
    ----------
    ems_meaning, ems_attribute : list[np.ndarray]
        Per-step ``(n, d)`` embeddings of the meaning and of the attribute encoder (the two
        views of a two-view encoder; the same arrays when one encoder serves both roles).
    attribute_kernel : callable
        The kernel ``K_C`` is built with over ``ems_attribute`` (:func:`kernel_for`); CCP only.
    probs, chosen_ids, step_texts : lists
        Per-step alternative probabilities, generated index, and the sentences the encoder saw
        (Semantic Density's dedup).
    gammas : list
        The meaning kernels, one score set per entry (``None`` = cosine).
    mode : str | None
        The function-word mode of the kernels (``None`` = raw kernels).
    baselines : iterable
        Which of :data:`BASELINES` to score.
    attribute_threshold, meaning_thresholds
        The attribute cut (scalar or band) and ``{gamma: cut}`` for CCP
        (:func:`calibrate_thresholds`); unused by KLE and Semantic Density.
    sd_weights : list | None
        ``semantic_density.semantic_density_weights(...)``; ``probs`` when ``None``.
    stopword_steps : list[bool] | None
        CCP's official skip per step (the generated token is a function word).

    Returns
    -------
    dict
        :func:`column_name` -> the per-step list of KLE / Semantic Density / CCP.
    """
    baselines = [b for b in BASELINES if b in set(baselines)]
    n_steps = len(ems_meaning)
    number_masks = number_masks if number_masks is not None else [None] * n_steps
    function_masks = function_masks if function_masks is not None else [None] * n_steps
    punctuation_masks = punctuation_masks if punctuation_masks is not None else [None] * n_steps
    needs_attribute = 'ccp' in baselines
    if needs_attribute and attribute_threshold is None:
        raise ValueError("the embedding CCP needs an attribute_threshold (calibrate_thresholds)")
    meaning_thresholds = meaning_thresholds or {}
    if needs_attribute:
        missing = [g for g in gammas if g not in meaning_thresholds]
        if missing:
            raise ValueError(f"the embedding CCP needs a meaning threshold per gamma; "
                             f"missing for {missing}")

    attribute_kernels = None
    if needs_attribute:
        attribute_kernels = [masked_kernel(ems_attribute[s], attribute_kernel, 'attribute', mode,
                                       number_masks[s], function_masks[s], punctuation_masks[s],
                                       restrict_function_kernel=restrict_function_kernel)
                         for s in range(n_steps)]

    scores = {}
    for gamma in gammas:
        kernel = kernel_for(gamma)
        meaning_kernels = [masked_kernel(ems_meaning[s], kernel, 'meaning', mode,
                                         number_masks[s], function_masks[s], punctuation_masks[s],
                                         restrict_function_kernel=restrict_function_kernel)
                           for s in range(n_steps)]
        if 'kle' in baselines:
            scores[column_name('kle', gamma, mode)] = kle_from_kernels(
                meaning_kernels, probs, t=kle_t, edge_scale=kle_edge_scale)
        if 'semantic_density' in baselines:
            relations = semantic_density_relations_from_kernels(meaning_kernels, step_texts, chosen_ids)
            scores[column_name('semantic_density', gamma, mode)] = calc_semantic_density(
                relations, sd_weights if sd_weights is not None else probs)
        if 'ccp' in baselines:
            relations = ccp_relations_from_kernels(meaning_kernels, attribute_kernels, chosen_ids,
                                                   meaning_thresholds[gamma], attribute_threshold,
                                                   stopword_steps=stopword_steps)
            scores[column_name('ccp', gamma, mode)] = calc_ccp(relations, probs)
    return scores
