"""Attribute-conditional von Neumann entropy over a step's alternatives.

Per generation step the top-n alternative continuations are embedded twice -- by a
*meaning* encoder and by an *attribute* encoder -- and the (graded) kernels over those
embeddings give H(M), H(C), H(M, C) and H(M | C) = H(M, C) - H(C); see
:func:`compute_vne_across_subsequences` and :func:`vne`. The token-type masks
(:func:`apply_token_type_masks`) overwrite the kernel entries the token strings
already decide (numbers, punctuation, function words, optionally a cross-type gate on
the attribute kernel and a name rule).
"""
from sklearn import metrics
import numpy as np
from scipy.linalg import expm
from sklearn.metrics.pairwise import cosine_similarity, rbf_kernel

_TINY = 1e-12

def sqdist_from_rbf(K, tiny=_TINY):
    """Dt = -log(K), the squared-distance matrix up to the factor gamma."""
    S = np.clip(np.asarray(K, dtype=np.float64), tiny, 1.0)
    D = -np.log(S)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    return D


def circumradius_sq(D, dedup_tol=1e-8, rcond=1e-10):
    D = np.asarray(D, dtype=np.float64)
    m = D.shape[0]
    if m == 0:
        return None, np.arange(0, dtype=int)

    keep = [0]
    for i in range(1, m):
        if all(D[i, j] > dedup_tol for j in keep):
            keep.append(i)
    keep = np.asarray(keep, dtype=int)

    Dk = D[np.ix_(keep, keep)]
    if Dk.shape[0] == 1:
        return 0.0, keep
    if not np.all(np.isfinite(Dk)):
        return None, keep

    ones = np.ones(Dk.shape[0])
    try:
        w = np.linalg.solve(Dk, ones)
    except np.linalg.LinAlgError:
        w = np.linalg.pinv(Dk, rcond=rcond) @ ones

    denom = float(ones @ w)
    if not np.isfinite(denom) or denom <= 0.0:
        return None, keep
    return 1.0 / (2.0 * denom), keep


def equidistant_similarity_from_background(K_bg, n_function, case='a'):
    """(cross, within) similarities for the function-word block, RBF kernel.

    Reads only the *content* block of the raw kernel -- the function words are
    placed at equal distance from the sphere those alternatives span, so their own
    embeddings never enter. That is what lets
    :func:`kernel_with_token_type_masks` leave them unembedded.
    """
    K_bg = np.asarray(K_bg, dtype=np.float64)
    if n_function == 0 or K_bg.shape[0] < 2:
        return None, None

    D_bg = sqdist_from_rbf(K_bg)
    R2, _ = circumradius_sq(D_bg)
    if R2 is None or not np.isfinite(R2) or R2 < 0.0:
        return None, None

    if case == 'a':
        return min(float(np.exp(-R2)), 1.0), 1.0
    elif case == 'b':
        r2 = 2.0 * n_function * R2 / (n_function + 1.0)
        s = min(float(np.exp(-r2)), 1.0)
        return s, s
    raise ValueError("case must be 'a' or 'b'")


def equidistant_similarity_rbf(K_raw, fw, case='a'):
    """(cross, within) similarities from the full kernel and the function mask."""
    fw = np.asarray(fw, dtype=bool)
    bg = ~fw
    q = int(fw.sum())
    if q == 0 or int(bg.sum()) < 2:
        return None, None
    return equidistant_similarity_from_background(
        np.asarray(K_raw, dtype=np.float64)[np.ix_(bg, bg)], q, case=case)


FUNCTION_MODES = ('low', 'equidistant')

#: Hard attribute checks on the *attribute* kernel from token types (``type_gate``).
#: ``None`` leaves the attribute kernel to the embedder. ``'cross-low'`` sets every pair of
#: alternatives of *different* types to ``low`` -- a number and a word, or punctuation and
#: a word, can never be competing values of one attribute, so the pair counts as different
#: in H(attribute) exactly as it does in H(joint) and drops out of H(M|E) -- and every pair
#: within one typed class to ``high`` (the number rule generalised). Pairs of untyped
#: alternatives (content words) keep the embedder's value; the meaning kernel is untouched.
TYPE_GATES = (None, 'cross-low')
#: Hard name / title rule (``name_mask``), driven by a per-alternative ``capitalized_mask``
#: (``utils.token_types.build_capitalized_ids``: -1 = not a name, equal ids = same word).
#: ``'hard'``: two *different* names get attribute ``high`` (one attribute) and meaning ``low``
#: (different values) -- the number rule for names -- and a name paired with any
#: non-name alternative gets ``low`` in both kernels. Two pieces of the same name keep the
#: embedder's values. Applied after the type gate and before the function-word block.
NAME_MASKS = (None, 'hard')
#: What a pair of punctuation alternatives gets (``punctuation_mode``). ``'high'`` (the
#: post-hoc default): one attribute slot and one meaning, in both kernels. ``'low'``: two
#: separate attributes with separate meanings, in both kernels, and it wins over the
#: ``cross-low`` gate's within-type ``high``. The decoders default to ``'low'``
#: (``decoding.mbr_decoding.kernel_mask_config``); every post-hoc caller keeps ``'high'``.
PUNCTUATION_MODES = ('high', 'low')
#: How the meaning and attribute sides are combined into the joint kernel (``combination``).
#: ``'soft'``: the two graded embedding kernels, multiplied element-wise. (The key is kept
#: in every metric spec so the record keys of a run are unchanged.)
VNE_COMBINATIONS = ('soft',)
#: Type classes derived from the masks when no ``type_ids`` are given.
_TYPE_UNTYPED, _TYPE_NUMBER, _TYPE_PUNCT = -1, 1, 2


def token_type_ids(n, number_mask=None, punctuation_mask=None, function_mask=None, type_ids=None):
    """Integer type class per alternative for the attribute-kernel type gate.

    ``type_ids`` (any integer classes, ``-1`` = untyped) wins when given -- that is the hook
    for a finer tagger (dates, quantities, ...). Otherwise numbers are class 1 and
    punctuation class 2, everything else untyped. Function-word alternatives are always
    untyped: their kernel block is written by ``function_mode``.
    """
    if type_ids is not None:
        ids = np.array(type_ids, dtype=np.int64, copy=True).ravel()
        if ids.shape[0] != n:
            raise ValueError(f"type_ids has length {ids.shape[0]}, expected {n}")
    else:
        ids = np.full(n, _TYPE_UNTYPED, dtype=np.int64)
        if number_mask is not None and np.asarray(number_mask).shape[0] == n:
            ids[np.asarray(number_mask, dtype=bool)] = _TYPE_NUMBER
        if punctuation_mask is not None and np.asarray(punctuation_mask).shape[0] == n:
            ids[np.asarray(punctuation_mask, dtype=bool)] = _TYPE_PUNCT
    if function_mask is not None and np.asarray(function_mask).shape[0] == n:
        ids[np.asarray(function_mask, dtype=bool)] = _TYPE_UNTYPED
    return ids


def apply_name_mask(K, role, capitalized_mask, high=1.0, low=0.001):
    """Overwrite the kernel entries the name / title rule decides (see :data:`NAME_MASKS`).

    ``capitalized_mask`` is a boolean mask (every name distinct) or an int array of name
    ids (``-1`` = not a name, equal ids = the same word).
    """
    cap = np.asarray(capitalized_mask)
    n = K.shape[0]
    if cap.shape[0] != n:
        return K
    ids = np.where(cap, np.arange(n), -1) if cap.dtype == bool else cap.astype(np.int64)
    is_name = ids >= 0
    if not is_name.any():
        return K
    both = is_name[:, None] & is_name[None, :]
    different = both & (ids[:, None] != ids[None, :])
    mixed = is_name[:, None] ^ is_name[None, :]
    np.fill_diagonal(different, False)
    np.fill_diagonal(mixed, False)
    K[different] = high if role == 'attribute' else low
    K[mixed] = low
    return K


def apply_type_gate(K, ids, type_gate, high=1.0, low=0.001):
    """Overwrite the attribute-kernel entries that the token types decide (see :data:`TYPE_GATES`)."""
    if type_gate is None:
        return K
    if type_gate not in TYPE_GATES:
        raise ValueError(f"type_gate must be one of {TYPE_GATES}, got {type_gate!r}")
    ids = np.asarray(ids)
    typed = ids >= 0
    if not typed.any():
        return K
    same = ids[:, None] == ids[None, :]
    involved = typed[:, None] | typed[None, :]
    cross = involved & ~same
    within = typed[:, None] & typed[None, :] & same
    np.fill_diagonal(cross, False)
    np.fill_diagonal(within, False)
    K[cross] = low
    K[within] = high
    return K

def apply_token_type_masks(K, role, number_mask=None, function_mask=None,
                           punctuation_mask=None, high=1.0, low=0.001,
                           function_mode='equidistant', function_case='a',
                           type_gate=None, type_ids=None, capitalized_mask=None,
                           punctuation_mode='high'):
    """``K`` with the token-type rules written in: number pairs (attribute ``high`` /
    meaning ``low``), punctuation pairs (``high``, or ``low`` under
    ``punctuation_mode='low'``, see :data:`PUNCTUATION_MODES`), for ``role='attribute'`` with
    ``type_gate`` set the cross-type gate of :func:`apply_type_gate` (types from the
    masks, or ``type_ids``), the name / title rule of :func:`apply_name_mask` when a
    ``capitalized_mask`` is given, and finally the function-word block
    (``function_mode``), which overwrites every entry of its rows."""
    if function_mode not in FUNCTION_MODES:
        raise ValueError(f"function_mode must be one of {FUNCTION_MODES}, "
                         f"got {function_mode!r}")
    if type_gate not in TYPE_GATES:
        raise ValueError(f"type_gate must be one of {TYPE_GATES}, got {type_gate!r}")
    if punctuation_mode not in PUNCTUATION_MODES:
        raise ValueError(f"punctuation_mode must be one of {PUNCTUATION_MODES}, "
                         f"got {punctuation_mode!r}")
    if (number_mask is None and function_mask is None and punctuation_mask is None
            and (type_gate is None or type_ids is None) and capitalized_mask is None):
        return K

    K_raw = np.array(K, dtype=np.float64, copy=True)
    K = np.array(K, dtype=np.float64, copy=True)
    n = K.shape[0]

    if number_mask is not None:
        num = np.asarray(number_mask, dtype=bool)
        if num.shape[0] == n and num.sum() > 1:
            num_pairs = np.outer(num, num)
            np.fill_diagonal(num_pairs, False)
            K[num_pairs] = high if role == 'attribute' else low

    pn_pairs = None
    if punctuation_mask is not None:
        pn = np.asarray(punctuation_mask, dtype=bool)
        if pn.shape[0] == n and pn.sum() > 1:
            pn_pairs = np.outer(pn, pn)
            np.fill_diagonal(pn_pairs, False)
            K[pn_pairs] = high if punctuation_mode == 'high' else low

    if type_gate is not None and role == 'attribute':
        ids = token_type_ids(n, number_mask, punctuation_mask, function_mask, type_ids)
        K = apply_type_gate(K, ids, type_gate, high=high, low=low)
        if pn_pairs is not None and punctuation_mode == 'low':
            # The gate writes every within-type pair high, punctuation included.
            K[pn_pairs] = low

    if capitalized_mask is not None:
        K = apply_name_mask(K, role, capitalized_mask, high=high, low=low)

    if function_mask is not None:
        fw = np.asarray(function_mask, dtype=bool)
        if fw.shape[0] == n and fw.any():
            bg = ~fw
            s_cross, s_within = function_block_similarities(
                K_raw[np.ix_(bg, bg)], int(fw.sum()), function_mode,
                function_case=function_case, high=high, low=low)

            within = np.outer(fw, fw)
            np.fill_diagonal(within, False)
            cross = np.zeros((n, n), dtype=bool)
            cross[fw, :] = True
            cross[:, fw] = True
            np.fill_diagonal(cross, False)
            cross &= ~within

            K[cross] = s_cross
            K[within] = s_within

    return K


def function_block_similarities(K_bg_raw, n_function, function_mode,
                                function_case='a', high=1.0, low=0.001):
    """(cross, within) kernel values of the function-word block.

    ``'low'`` pushes function words away from everything else and keeps them
    similar to each other; ``'equidistant'`` places them on the circumsphere of
    the content alternatives (:func:`equidistant_similarity_from_background`),
    falling back to ``high`` when that geometry is degenerate -- fewer than two
    content alternatives, or no usable circumradius.
    """
    if function_mode not in FUNCTION_MODES:
        raise ValueError(f"function_mode must be one of {FUNCTION_MODES}, "
                         f"got {function_mode!r}")
    if function_mode == 'low':
        # Function words are pushed away from everything, themselves included:
        # they carry no attribute, so they should not tie alternatives together.
        return low, low
    s_cross, s_within = equidistant_similarity_from_background(
        K_bg_raw, n_function, case=function_case)
    if s_cross is None:
        return high, high
    return s_cross, s_within


def kernel_with_token_type_masks(Y, kernel, role, number_mask=None, function_mask=None,
                                 punctuation_mask=None, high=1.0, low=0.001,
                                 function_mode='equidistant', function_case='a',
                                 restrict_function_kernel=False, type_gate=None, type_ids=None,
                                 capitalized_mask=None, punctuation_mode='high'):
    """The step's kernel with the token-type masks applied.

    Equivalent to ``apply_token_type_masks(kernel(Y, Y), ...)``, and that is
    exactly what it does by default. With ``restrict_function_kernel`` the kernel
    is evaluated only on the non-function-word rows of ``Y`` and the function-word
    block is written from :func:`function_block_similarities` instead: the masking
    overwrites every entry of those rows anyway, so the values are the same, but
    an (n, n) kernel over ``n`` alternatives becomes an (m, m) one over the ``m``
    content alternatives -- and the skipped rows of ``Y`` are never read, which is
    what lets the pipeline leave them unembedded (they arrive as NaN).

    The one difference to the unrestricted path is the function-word *diagonal*,
    which is set to 1.0 rather than ``kernel(y_i, y_i)``: both kernels in use are
    1.0 on the diagonal (RBF exactly, cosine up to float rounding of a normalized
    vector).
    """
    Y = np.asarray(Y)
    n = Y.shape[0]
    fw = None if function_mask is None else np.asarray(function_mask, dtype=bool)

    if not restrict_function_kernel or fw is None or fw.shape[0] != n or not fw.any():
        K = np.asarray(kernel(Y, Y), dtype=np.float64)
        return apply_token_type_masks(K, role, number_mask, function_mask, punctuation_mask,
                                      high=high, low=low, function_mode=function_mode,
                                      function_case=function_case, type_gate=type_gate,
                                      type_ids=type_ids, capitalized_mask=capitalized_mask,
                                      punctuation_mode=punctuation_mode)

    bg = ~fw
    K = np.empty((n, n), dtype=np.float64)
    if bg.any():
        K_bg_raw = np.asarray(kernel(Y[bg], Y[bg]), dtype=np.float64)
        s_cross, s_within = function_block_similarities(
            K_bg_raw, int(fw.sum()), function_mode, function_case=function_case,
            high=high, low=low)
        # The number / punctuation blocks only ever involve content alternatives
        # (build_token_type_masks assigns each alternative one type), so applying
        # them to the content block is the same as applying them to the full one.
        K[np.ix_(bg, bg)] = apply_token_type_masks(
            K_bg_raw, role,
            None if number_mask is None else np.asarray(number_mask, dtype=bool)[bg],
            None,
            None if punctuation_mask is None else np.asarray(punctuation_mask, dtype=bool)[bg],
            high=high, low=low, function_mode=function_mode, function_case=function_case,
            type_gate=type_gate, type_ids=None if type_ids is None else np.asarray(type_ids)[bg],
            capitalized_mask=None if capitalized_mask is None else np.asarray(capitalized_mask)[bg],
            punctuation_mode=punctuation_mode)
    else:
        # Nothing to be equidistant from: every alternative is a function word.
        s_cross, s_within = function_block_similarities(
            np.zeros((0, 0)), int(fw.sum()), function_mode, function_case=function_case,
            high=high, low=low)

    K[np.ix_(fw, bg)] = s_cross
    K[np.ix_(bg, fw)] = s_cross
    K[np.ix_(fw, fw)] = s_within
    idx = np.flatnonzero(fw)
    K[idx, idx] = 1.0
    return K


# ------------------------------------------------------------------
def compute_vne_across_subsequences(ems_meaning, ems_attribute, probs, kernel, mode = 'soft',
                                    gamma_diff_meaning = None, gamma_diff_attribute = None,
                                    number_masks = None, function_masks = None, punctuation_masks = None,
                                    function_mode = 'equidistant', norm_mode = 'selection',
                                    restrict_function_kernel = False, type_gate = None, type_ids = None,
                                    capitalized_masks = None, kernel_attribute = None):
    """Per-step meaning / attribute / conditional / joint VNE (the ``'soft'`` combination).

    ``kernel`` builds the meaning kernel and ``kernel_attribute`` the attribute kernel, on its own
    and as the attribute factor of the joint; ``None`` (the default) uses ``kernel`` for both.
    The joint kernel is the element-wise product of the (masked) meaning and attribute kernels,
    and the conditional entropy is ``H(M | C) = H(M, C) - H(C)``.

    ``type_gate`` (see :data:`TYPE_GATES`) adds the cross-type hard check to the attribute
    kernel; ``type_ids`` is an optional per-step list of integer type classes for it
    (default: numbers and punctuation from the masks). ``capitalized_masks`` is a per-step
    list of name ids (``utils.token_types.build_capitalized_ids``) that switches on the
    name / title rule (see :data:`NAME_MASKS`).
    """
    if mode not in VNE_COMBINATIONS:
        raise ValueError(f"mode must be one of {VNE_COMBINATIONS}, got {mode!r}")
    entropies_meaning = []
    entropies_attribute = []
    entropies_cond = []
    entropies_joint = []
    if number_masks is None:
        number_masks = [None] * len(ems_meaning)
    if function_masks is None:
        function_masks = [None] * len(ems_meaning)
    if punctuation_masks is None:
        punctuation_masks = [None] * len(ems_meaning)
    if type_ids is None:
        type_ids = [None] * len(ems_meaning)
    if capitalized_masks is None:
        capitalized_masks = [None] * len(ems_meaning)
    for (ems_meaning_step, ems_attribute_step, probs_step, num_mask, func_mask, punct_mask, tids,
         cap_mask) in zip(ems_meaning, ems_attribute, probs, number_masks, function_masks,
                          punctuation_masks, type_ids, capitalized_masks):
        if mode == 'soft':
            entropy_meaning, _ = vne(ems_meaning_step, kernel=kernel, mode=norm_mode, probs=probs_step, gamma_diff_meaning=gamma_diff_meaning, gamma_diff_attribute=gamma_diff_attribute,
                                     role='meaning', number_mask=num_mask, function_mask=func_mask, punctuation_mask=punct_mask, function_mode=function_mode,
                                     restrict_function_kernel=restrict_function_kernel, type_gate=type_gate, type_ids=tids, capitalized_mask=cap_mask)
            entropies_meaning.append(entropy_meaning)

            entropy_attribute, _ = vne(ems_attribute_step, kernel=kernel, kernel_attribute=kernel_attribute, mode=norm_mode, probs=probs_step, gamma_diff_meaning=gamma_diff_meaning, gamma_diff_attribute=gamma_diff_attribute,
                                   role='attribute', number_mask=num_mask, function_mask=func_mask, punctuation_mask=punct_mask, function_mode=function_mode,
                                   restrict_function_kernel=restrict_function_kernel, type_gate=type_gate, type_ids=tids, capitalized_mask=cap_mask)
            entropies_attribute.append(entropy_attribute)

            entropy_joint, _ = vne(ems_meaning_step, kernel=kernel, kernel_attribute=kernel_attribute, mode=norm_mode, probs=probs_step, Y2=ems_attribute_step, gamma_diff_meaning=gamma_diff_meaning, gamma_diff_attribute=gamma_diff_attribute,
                                   number_mask=num_mask, function_mask=func_mask, punctuation_mask=punct_mask, function_mode=function_mode,
                                   restrict_function_kernel=restrict_function_kernel, type_gate=type_gate, type_ids=tids, capitalized_mask=cap_mask)
            entropies_joint.append(entropy_joint)
            
            cond_entropy = entropy_joint - entropy_attribute
            entropies_cond.append(cond_entropy)
    return entropies_meaning, entropies_attribute, entropies_cond, entropies_joint

def get_heat_kernel(W, gamma_diff):
    EPS = 1e-12
    D = np.diag(np.sum(W, axis=1))
    L = D - W
    K_heat = expm(-gamma_diff * L)
    d = np.sqrt(np.diag(K_heat)) + EPS
    return K_heat / np.outer(d, d)


def scale_entropy(entropy, n_classes):
    max_entropy = -np.log(1.0 / n_classes)  # For a discrete distribution with num_classes
    scaled_entropy = entropy / max_entropy
    return scaled_entropy

def vne(Y, kernel=lambda x, y: metrics.pairwise.rbf_kernel(x, y, gamma=1), mode = 'selection', probs = None, eps=1e-10, Y2 = None,
        gamma_diff_meaning = None, gamma_diff_attribute = None,
        role = None, number_mask = None, function_mask = None, punctuation_mask = None,
        function_mode = 'equidistant', restrict_function_kernel = False,
        type_gate = None, type_ids = None, capitalized_mask = None, kernel_attribute = None,
        punctuation_mode = 'high'):
    """Von Neumann entropy of one step's (masked, probability-weighted) kernel.

    With ``Y2=None`` the entropy of the kernel over ``Y`` in ``role`` ('meaning' or
    'attribute'); with ``Y2`` the entropy of the joint kernel ``K_M(Y) * K_C(Y2)``. Returns
    ``(entropy, kernel_std)``; the entropy is divided by ``log n`` (:func:`scale_entropy`).

    ``kernel_attribute`` builds the attribute-role kernel (``role='attribute'``, and ``Y2`` of the
    joint); ``None`` means the attribute side uses ``kernel`` like the meaning side.
    """
    if kernel_attribute is None:
        kernel_attribute = kernel

    def _normalize_vne_kernel(K):
        if mode == 'sampling':
            K = K / n
        else:
            p = np.array(probs, dtype=np.float64)
            p = p / p.sum()
            D = np.diag(np.sqrt(p))
            K = D @ K @ D
        return K

    def _entropy_from(K):
        """Computes VNE and kernel std from a raw kernel matrix K."""
        K = _normalize_vne_kernel(K)

        std = K.std()
        evals = np.linalg.eigvalsh(K)
        evals = evals[evals > 1e-8]
        
        if evals.size == 0:
            return 0.0, 0.0
        if n != 1:
            vne = -np.sum(evals * np.log(evals))
        else: 
            vne = 0
            std = 0
        vne = scale_entropy(vne, K.shape[0])
        return vne, std

    n = Y.shape[0]
    if n == 1: 
        return 0, 0

    if Y2 is None:
        YY = kernel_with_token_type_masks(Y, kernel_attribute if role == 'attribute' else kernel, role, number_mask, function_mask,
                                          punctuation_mask, function_mode=function_mode,
                                          restrict_function_kernel=restrict_function_kernel,
                                          type_gate=type_gate, type_ids=type_ids,
                                          capitalized_mask=capitalized_mask,
                                          punctuation_mode=punctuation_mode)

        gamma_diff = gamma_diff_attribute if role == 'attribute' else gamma_diff_meaning
        if gamma_diff is not None:
            YY = get_heat_kernel(YY, gamma_diff)
        return _entropy_from(YY)
    else:
        # Joint = meaning-kernel * attribute-kernel; mask each factor by its own role.
        YY = kernel_with_token_type_masks(Y, kernel, 'meaning', number_mask, function_mask,
                                          punctuation_mask, function_mode=function_mode,
                                          restrict_function_kernel=restrict_function_kernel,
                                          type_gate=type_gate, type_ids=type_ids,
                                          capitalized_mask=capitalized_mask,
                                          punctuation_mode=punctuation_mode)
        Y2Y2 = kernel_with_token_type_masks(Y2, kernel_attribute, 'attribute', number_mask, function_mask,
                                            punctuation_mask, function_mode=function_mode,
                                            restrict_function_kernel=restrict_function_kernel,
                                          type_gate=type_gate, type_ids=type_ids,
                                          capitalized_mask=capitalized_mask,
                                          punctuation_mode=punctuation_mode)

        if gamma_diff_meaning is not None:
            YY = get_heat_kernel(YY, gamma_diff_meaning)
        if gamma_diff_attribute is not None:
            Y2Y2 = get_heat_kernel(Y2Y2, gamma_diff_attribute)

        YY2_joint = np.multiply(YY, Y2Y2)
        return _entropy_from(YY2_joint)
