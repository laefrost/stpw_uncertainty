"""The metric grid of a compute run, and the helpers that read a spec dict.

Which VNE configs ``compute_uncertainty.py`` scores, the record key each is stored
under, and how a config's ``targeted`` mode decides what the encoder does. Kept
import-light (numpy and ``uncertainty.vne`` only).
"""

import numpy as np

from uncertainty.vne import FUNCTION_MODES, NAME_MASKS, TYPE_GATES, VNE_COMBINATIONS

# --- the default metric grid ---------------------------------------------------

#: The SE config (NLI meaning / attribute classes), always the first entry of a run. The
#: values are its historical record key: SE partitions the alternatives, hence 'hard'.
SE_METRIC = {'name': 'se', 'attribute_info': 'nli', 'gamma': None, 'combination': 'hard',
             'gamma_diff_meaning': None, 'gamma_diff_attribute': None, 'targeted': None}
#: The default VNE gamma grid, as the ``--vne_grid_gammas`` string: one kernel per entry,
#: ``'cos'`` for the cosine kernel or an RBF gamma. Integers stay integers so the stage
#: name the analysis code keys on reads ``vne_rbf1_...``, not ``vne_rbf1.0_...``.
DEFAULT_GAMMAS = '0.00001,0.001,0.1,1,3,5,6,7'
#: The one combination of the meaning and attribute kernels: their element-wise product.
COMBINATION = 'soft'
DEFAULT_TARGETED = 'low'

#: Spec keys every config carries, in the order :func:`metric_name` writes them. The
#: metric *name* is the serialised dict, so the order is part of the stored key.
SPEC_KEYS = ('name', 'attribute_info', 'gamma', 'combination', 'gamma_diff_meaning',
             'gamma_diff_attribute', 'targeted')
#: Spec keys written into a metric name only when set (mirrored by utils.eval.OPTIONAL_SPEC_KEYS).
#: ``gamma_attribute`` is the attribute kernel's own width (see :func:`attribute_kernel_gamma`); unset,
#: the attribute kernel is the meaning kernel ``gamma``, which is every config before it existed.
OPTIONAL_SPEC_KEYS = ('type_gate', 'name_mask', 'gamma_attribute')


def parse_gamma(text):
    """``'cos'`` -> None (cosine kernel); ``'1'`` -> 1; ``'0.1'`` -> 0.1."""
    t = str(text).strip().lower()
    if t in ('cos', 'cosine', 'none'):
        return None
    try:
        return int(t)
    except ValueError:
        return float(t)


def parse_gammas(text):
    """The ``--vne_grid_gammas`` string as a list of kernels (see :func:`parse_gamma`)."""
    return [parse_gamma(g) for g in str(text).split(',') if g.strip()]


def parse_targeted(targeted):
    """The ``--vne_grid_targeted`` value(s) as the list of function-word modes the plain
    configs run in: one mode (``'low'`` / ``'equidistant'`` / ``'none'`` / ``None``, see
    ``vne.FUNCTION_MODES``) or a list of them. ``'none'`` becomes ``None`` (no token-type
    mask). Duplicates are dropped, order kept, so ``['low', 'none']`` scores both modes in
    one run.
    """
    if targeted is None or isinstance(targeted, str):
        targeted = [targeted]
    modes = []
    for mode in targeted:
        if mode == 'none':
            mode = None
        if mode is not None and mode not in FUNCTION_MODES:
            raise ValueError(f"targeted must be None/'none' or one of {FUNCTION_MODES}, got {mode!r}")
        if mode not in modes:
            modes.append(mode)
    return modes


def _attribute_pairs(gamma, attribute_gammas):
    """The ``gamma_attribute`` values one gamma of the grid gets; ``None`` = tied.

    Without ``attribute_gammas`` only the tied config (attribute kernel = meaning kernel). With them,
    one config per attribute kernel, written as the tied config when it equals ``gamma`` so its
    record key is the one earlier runs used.
    """
    if attribute_gammas is None:
        return [None]
    pairs = []
    for attribute in attribute_gammas:
        value = None if attribute == gamma else ('cos' if attribute is None else attribute)
        if value not in pairs:
            pairs.append(value)
    return pairs


def build_metrics(gammas, targeted, attribute_gammas=None):
    """The VNE configs of one run, as spec dicts in the key order :func:`metric_name` reads.

    Per (gamma, attribute gamma) four configs: the plain one, one with the cross-type gate on
    the attribute kernel (``type_gate='cross-low'``), one with the name / title rule
    (``name_mask='hard'``) and one with both. The hard rules read the token-type masks
    and always run in the ``'low'`` function-word mode, whatever ``targeted`` says.

    ``targeted`` is one function-word mode or a list of them (:func:`parse_targeted`;
    ``'none'`` / ``None`` = no token-type mask). With several, the *plain* config is
    written once per mode, in that order, and the three gated variants once -- so
    ``['none', 'low']`` scores both treatments in one run (five configs per cell).

    ``attribute_gammas`` (parsed like ``gammas``; ``None`` = cosine) gives the attribute kernel its
    own width: the configs then run over every (meaning ``gamma``, attribute gamma) pair, the
    attribute one stored as ``gamma_attribute`` unless it equals ``gamma``. ``None`` (the default)
    ties the attribute kernel to ``gamma``.
    """
    modes = parse_targeted(targeted)
    if attribute_gammas is not None:
        attribute_gammas = list(attribute_gammas)
        if not attribute_gammas:
            raise ValueError("attribute_gammas is empty; pass None to tie the attribute kernel to gamma")
    gated = 'low'
    metrics = []
    for gamma in gammas:
        for gamma_attribute in _attribute_pairs(gamma, attribute_gammas):
            base = {'name': 'vne', 'attribute_info': 'embedding', 'gamma': gamma,
                    'combination': COMBINATION, 'gamma_diff_meaning': None,
                    'gamma_diff_attribute': None, 'targeted': modes[0]}
            if gamma_attribute is not None:
                base['gamma_attribute'] = gamma_attribute
            # One plain config per function-word mode; the gated variants below are
            # always 'low', so they are written once however many modes there are.
            metrics.extend({**base, 'targeted': mode} for mode in modes)
            metrics.append({**base, 'targeted': gated, 'type_gate': 'cross-low'})
            metrics.append({**base, 'targeted': gated, 'name_mask': 'hard'})
            metrics.append({**base, 'targeted': gated, 'type_gate': 'cross-low', 'name_mask': 'hard'})
    return metrics


def default_metrics(gammas=DEFAULT_GAMMAS, targeted=DEFAULT_TARGETED, attribute_gammas=None):
    """The metric list of a default run: SE, then :func:`build_metrics` over the grid.

    ``gammas`` is the ``--vne_grid_gammas`` string (or an already parsed list); ``targeted``
    is the ``--vne_grid_targeted`` value(s), one mode or a list (:func:`parse_targeted`):
    ``'none'`` / ``None`` applies no token-type mask to the plain configs, several modes
    give one plain config per mode. ``attribute_gammas`` is the ``--vne_grid_attribute_gammas``
    string (or a parsed list); ``None`` / ``''`` ties the attribute kernel to ``gamma``.
    """
    if isinstance(gammas, str):
        gammas = parse_gammas(gammas)
    if isinstance(attribute_gammas, str):
        attribute_gammas = parse_gammas(attribute_gammas) or None
    return [dict(SE_METRIC)] + build_metrics(list(gammas), targeted, attribute_gammas=attribute_gammas)


# --- reading a spec ------------------------------------------------------------

def metric_stage_name(metric):
    """Compact timing-stage label for one metric config, e.g.
    ``vne_rbf5_soft_targeted-low_embedding`` / ``vne_cos_soft_embedding`` / ``se``; a config
    with its own attribute kernel reads ``vne_rbf5_attribute-rbf0.1_soft_targeted-low_embedding``."""
    if metric['name'] == 'se':
        # SE, or 'se_targeted-<mode>' for its twin under another baseline function-word
        # mode (a run with several --function_masking modes).
        targeted = metric.get('targeted')
        return 'se' if targeted is None else f'se_targeted-{targeted}'
    kernel = 'cos' if metric['gamma'] is None else f"rbf{metric['gamma']}"
    parts = ['vne', kernel]
    # The attribute kernel's own width, right after the meaning kernel; only when set.
    if metric.get('gamma_attribute') is not None:
        attribute = metric['gamma_attribute']
        parts.append('attribute-cos' if str(attribute).lower() in ('cos', 'cosine') else f"attribute-rbf{attribute}")
    parts.append(metric['combination'])
    if metric['targeted'] is not None:
        parts.append(f"targeted-{metric['targeted']}")
    # Only present when set, so stage names of existing (undiffused) configs are
    # unchanged -- but two configs differing only in diffusion time stay distinct.
    gdm, gdc = metric['gamma_diff_meaning'], metric['gamma_diff_attribute']
    if gdm is not None or gdc is not None:
        parts.append(f"diff-m{gdm}-c{gdc}")
    # Cross-type hard check on the attribute kernel (uncertainty.vne.TYPE_GATES);
    # written only when set, so stage names of every existing config are unchanged.
    if metric.get('type_gate') is not None:
        parts.append(f"typegate-{metric['type_gate']}")
    if metric.get('name_mask') is not None:
        parts.append(f"names-{metric['name_mask']}")
    parts.append(metric['attribute_info'])
    return '_'.join(parts)


def metric_name(metric):
    """The ``metrics_results[..]['metric']`` key of one config: its spec dict serialised as
    ``key: value_key: value...``. The optional keys (:data:`OPTIONAL_SPEC_KEYS`) are written
    last, in that fixed order, and only when set -- so the names, and therefore every lookup
    of pre-existing results, are unchanged for configs without them, and the order in which
    a spec dict lists them does not matter."""
    base = [f'{k}: {v}' for k, v in metric.items() if k not in OPTIONAL_SPEC_KEYS]
    optional = [f'{k}: {metric[k]}' for k in OPTIONAL_SPEC_KEYS if metric.get(k) is not None]
    return "_".join(base + optional)


def check_mask_rules(metric):
    """Raise unless the spec's ``type_gate`` / ``name_mask`` are valid and have a targeted config.

    The same checks ``compute_uncertainty.uq_pipe`` makes before scoring: both
    rules read the token-type masks, which only a targeted (``'low'`` / ``'equidistant'``)
    config applies.
    """
    targeted = metric.get('targeted')
    if targeted is not None and targeted not in FUNCTION_MODES:
        raise ValueError(f"metric['targeted'] must be None or one of {FUNCTION_MODES}, "
                         f"got {targeted!r}")
    type_gate = metric.get('type_gate')
    if type_gate not in TYPE_GATES:
        raise ValueError(f"metric['type_gate'] must be one of {TYPE_GATES}, got {type_gate!r}")
    if type_gate is not None and targeted is None:
        raise ValueError("metric['type_gate'] needs the token-type masks: set "
                         "metric['targeted'] to 'low' or 'equidistant'")
    name_mask = metric.get('name_mask')
    if name_mask not in NAME_MASKS:
        raise ValueError(f"metric['name_mask'] must be one of {NAME_MASKS}, got {name_mask!r}")
    if name_mask is not None and targeted is None:
        raise ValueError("metric['name_mask'] needs a targeted config ('low' / 'equidistant')")


def attribute_kernel_gamma(metric):
    """The attribute kernel's gamma of a spec: an RBF width, or ``None`` for the cosine kernel.

    ``gamma_attribute`` unset (absent / ``None``) means the attribute kernel is the meaning kernel,
    so this is ``metric['gamma']``; ``'cos'`` asks for the cosine kernel, a positive number
    for an RBF of that width.
    """
    gamma_attribute = metric.get('gamma_attribute')
    if gamma_attribute is None:
        return metric['gamma']
    if metric.get('combination') != COMBINATION:
        raise ValueError(f"metric['gamma_attribute'] needs combination={COMBINATION!r}, "
                         f"got combination={metric.get('combination')!r}")
    if isinstance(gamma_attribute, str):
        if gamma_attribute.strip().lower() in ('cos', 'cosine'):
            return None
        try:
            gamma_attribute = parse_gamma(gamma_attribute)
        except ValueError:
            raise ValueError(f"metric['gamma_attribute'] must be 'cos' or a positive number, "
                             f"got {metric['gamma_attribute']!r}") from None
    if isinstance(gamma_attribute, bool) or not isinstance(gamma_attribute, (int, float)) or not gamma_attribute > 0:
        raise ValueError(f"metric['gamma_attribute'] must be 'cos' or a positive number, "
                         f"got {metric['gamma_attribute']!r}")
    return gamma_attribute


def uniform_weights(probs):
    """Per-step uniform weights, ``1/n`` for each of a step's ``n`` alternatives (``--use_uniform``)."""
    return [np.full(len(step), 1.0 / len(step), dtype=np.float64) if len(step) else np.zeros(0)
            for step in probs]


# --- what the run's configs imply for the encoder ------------------------------------

def function_embedding_blockers(metrics):
    """Metric configs that need embeddings for the function-word alternatives.

    A targeted ('low'/'equidistant') VNE config writes the whole function-word
    block of its kernel from the masking rule (see
    ``vne.kernel_with_token_type_masks``), so it never reads those rows; a
    ``targeted=None`` config takes the raw kernel and does. SE needs no embeddings
    at all. Returns ``[(stage_name, reason), ...]`` -- empty means the encoder can
    skip the function-word alternatives outright.
    """
    blockers = []
    for metric in metrics:
        if metric.get('name') != 'vne':
            continue
        if metric.get('targeted') is None:
            blockers.append((metric_stage_name(metric),
                             "targeted=None reads the unmasked kernel"))
    return blockers


def targeted_modes(metrics):
    """The distinct function-word modes the run's VNE configs ask for."""
    modes = []
    for metric in metrics:
        mode = metric.get('targeted') if metric.get('name') == 'vne' else None
        if mode is not None and mode not in modes:
            modes.append(mode)
    return modes
