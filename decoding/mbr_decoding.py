"""Attribute-conditional Bayes-optimal (MBR) decoding, Section 4.2.

At every decoding step t the top-N single-token continuations
A = {y_<=t^j}_{j=1..N}, their re-normalized probabilities eta in Delta^{N-1}
and their meaning/attribute embeddings {(m_j, c_j)} define the empirical belief
over what the answer is about to become. As in MBR decoding over a finite
candidate set, the action space is restricted to A itself, so no latent action has to be
constructed: the empirical Bayes risk of alternative j is

    R_j = sum_i eta_i [K_C]_{ji} (1 - [K_M]_{ji}),                   (Eq. 10)

with the RBF kernels [K_M]_{ji} = exp(-gamma ||m_j - m_i||^2) and
[K_C]_{ji} = exp(-gamma ||c_j - c_i||^2) over L2-normalized embeddings, and the
emitted token is its minimizer

    y_t = y_t^{j*},   j* = argmin_j R_j.                             (Eq. 11)

``gamma`` follows the convention the post-hoc metrics already use (see
``compute_uncertainty.uq_pipe``):
a float selects the RBF kernel with that bandwidth, and ``gamma=None`` falls
back on the cosine kernel <x, y>. On unit rows the two are monotonically
related -- ||x - y||^2 = 2 - 2<x, y>, so the RBF kernel is exp(-2 gamma
(1 - cos)) -- but the RBF one is bounded in (0, 1], which matters below.
``gamma`` is the meaning kernel's width and, by default, the attribute kernel's
too; ``gamma_attribute`` gives K_C a width of its own, with the post-hoc spec
key's convention (:func:`resolve_gamma_attribute`).

Reading of the loss: (1 - [K_M]_{ji}) is how far alternative i's meaning sits
from j's, and [K_C]_{ji} gates that distance by how much the two share an
attribute. What costs j is meaning disagreement among alternatives that make the
same attribute; an alternative about something else entirely ([K_C]_{ji} ~ 0)
leaves j's risk untouched. The diagonal drops out by itself (K_M[j, j] = 1 for the RBF kernel and for
the cosine kernel on unit rows), so R_j is an expectation over the *other*
alternatives, and the minimum R_{j*} doubles as a per-step, task-aware
uncertainty signal: it is small when the belief agrees on the attribute it is
making, large when the alternatives commit to the same attribute while pulling its
meaning apart.

Under the RBF kernel both factors are non-negative -- K_C in (0, 1] and
(1 - K_M) in [0, 1) -- so R_j lands in [0, 1) and reads directly as a risk.
(The cosine fallback has no such bound: K_C then goes negative for opposed
attributes, which *lowers* R_j, and the risk only lies in [-2, 2].)

``mbr_mean_meaning_step`` is the unconditional baseline of the same rule: drop
the attribute gate, K_C = 1, and Eq. 10 collapses to the classical consensus MBR
risk R_j = 1 - sum_i eta_i [K_M]_ji over the meaning space alone.

``attribute_aware_bayes_step`` (``--decoding_strategy mbr_attr``) keeps both
kernels but divides Eq. 10 by the attribute mass it was taken over,

    R_j = sum_{i != j} w_i [K_C]_ji (1 - [K_M]_ji) / sum_{i != j} w_i [K_C]_ji,

with w = eta, or uniform under ``weighted=False``: the mean meaning distance
from j to the *other* alternatives that make its attribute. An alternative that
shares its attribute with nobody no longer gets a risk of ~0 for it; where nobody
shares it at all the risk is +inf. ``cond_beam_attr`` branches into the
alternatives where this quantity is largest. See the section header above
:func:`attribute_aware_risks`.

The second half of the module keeps the same two kernels but stops collapsing
the step to one token: ``attribute_conditional_beam_step`` decides whether a beam
should branch here (from the attribute-conditional VNE) and which alternatives are
worth a beam -- either the meaning-central ones (total meaning distance d_j) or,
under ``branch_mode='diverse'``, the attribute-conditionally most dispersed ones
(d_j = sum_{i != j} [K_C]_ji (1 - [K_M]_ji), the summand Eq. 10 itself is built
from). See the section header above it.

``sem_beam`` (in ``decoding.strategies``) keeps HF's beam search whole -- every
hypothesis expanded over the full vocabulary -- and steers only the score the
candidates are *pruned* on, adding to ``sum log p`` a hypothesis-level
H(M | C) term and a token-level risk term, each in either direction:
"evade"/"seek" the unsettled fact slots, and prefer the "agree"ing / "diverse"
readings of a shared attribute. See the section header above
:func:`sem_beam_risks`.

The embeddings the decoders read are of the post-hoc UQ view of each
alternative, not of the whole answer: ``question + ' ' + the last sentence of
prefix + candidate`` (:func:`encoder_texts`, ``--mbr_encoder_prefix``), so one
token is measured against its own sentence rather than diluted by everything
the answer said before it.

Every kernel here can carry the post-hoc token-type masks (``masks=``, built
per step by :func:`step_kernel_masks` from a :func:`kernel_mask_config`): the
number / punctuation / function-word rules of
``uncertainty.vne.apply_token_type_masks``, the attribute-kernel type
gate and the name rule, written into K_M with ``role='meaning'`` and into K_C
with ``role='attribute'`` as the post-hoc VNE writes them -- except that a
punctuation pair is low in both kernels here by default, where the post-hoc
masks make it high (``--kernel_punctuation``). See the section header above
:func:`kernel_mask_config` for what that does to a *decoding* rule, which the
post-hoc metrics never had to ask.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity, rbf_kernel

# The conditional-VNE gate of ``attribute_conditional_beam_step`` is the post-hoc
# 'soft' conditional entropy, so it calls the post-hoc implementation rather
# than growing a second one here. uncertainty.vne imports nothing from
# models or decoding, so this direction stays acyclic.
from uncertainty.vne import (FUNCTION_MODES, NAME_MASKS,
                             PUNCTUATION_MODES, TYPE_GATES,
                             apply_token_type_masks, vne)
# The attribute kernel's own width reads the post-hoc ``gamma_attribute`` convention
# from its one implementation (metric_specs imports numpy and vne only).
from uncertainty.metric_specs import attribute_kernel_gamma
# The per-alternative last sentence the NLI estimator already compares (nltk only).
from uncertainty.nli_texts import last_sentence
# The token-type masks are read off the step's token strings by the same
# builders the post-hoc pipeline uses (numpy + re only, nothing from models).
from utils.token_types import build_capitalized_ids, build_token_type_masks

_EPS = 1e-12

#: Default RBF bandwidth, one of the gammas the post-hoc VNE specs sweep
#: (see ``uncertainty.metric_specs.DEFAULT_GAMMAS``).
#: Every default below, including --mbr_gamma's, is derived from this.
DEFAULT_GAMMA = 5.0


def _unit_rows(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[None, :]
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, _EPS)


def resolve_gamma_attribute(gamma, gamma_attribute=None):
    """The attribute kernel K_C's width: an RBF gamma, or None for the cosine kernel.

    Same convention as the post-hoc ``gamma_attribute`` spec key, whose reader
    (``metric_specs.attribute_kernel_gamma``) this defers to: ``gamma_attribute=None``
    ties K_C to the meaning kernel's ``gamma`` -- every run before the flag
    existed -- ``'cos'`` asks for the cosine kernel, and a positive number for
    an RBF of that width. ``None`` cannot also mean cosine here, since it
    already means "tied". The decoders' joint kernel is always the soft product
    K_M * K_C, so the spec reader's soft-only rule never fires.

    Raises
    ------
    ValueError
        For anything that is neither None, 'cos' nor a positive number.
    """
    return attribute_kernel_gamma({'gamma': gamma, 'gamma_attribute': gamma_attribute,
                               'combination': 'soft'})


#: What the encoders are given per alternative (``--mbr_encoder_prefix``):
#: 'sentence' is the post-hoc UQ view, the question followed by the last sentence
#: of prefix + candidate; 'full' is the whole decoded answer so far plus the
#: candidate, with no question -- every decoding run before the flag existed.
ENCODER_PREFIXES = ('sentence', 'full')
DEFAULT_ENCODER_PREFIX = 'sentence'


def encoder_texts(candidate_texts, question=None, prefix=DEFAULT_ENCODER_PREFIX):
    """The texts one step's alternatives are embedded as.

    Under ``prefix='sentence'`` this is the non-QA branch of the post-hoc
    pipeline (``compute_uncertainty.py``), so a decoding kernel and a
    post-hoc kernel over the same alternatives are built from the same strings:
    the last ``nltk.sent_tokenize`` sentence of every candidate text, prefixed
    with ``question + ' '`` when there is a question.

    Each alternative is reduced on its own (``nli_texts.last_sentence``). A
    whitespace candidate after text already reads as the current sentence --
    the tokenizer drops the trailing whitespace -- and the only text it finds
    no sentence in is one that is whitespace throughout, i.e. while the answer
    so far is empty. Its current sentence is then the empty one. This is where
    the post-hoc code differs: there such a step falls back to the full texts
    for *every* alternative. A missing punkt model still raises.

    Parameters
    ----------
    candidate_texts : list of str
        The decoded prefix + candidate of every alternative.
    question : str, optional
        Prepended under 'sentence'; ignored under 'full'.
    prefix : str, optional
        One of ``ENCODER_PREFIXES``. Default ``DEFAULT_ENCODER_PREFIX``.

    Returns
    -------
    list of str, one per alternative.
    """
    if prefix not in ENCODER_PREFIXES:
        raise ValueError(f'encoder prefix must be one of {ENCODER_PREFIXES}, '
                         f'got {prefix!r}')
    texts = list(candidate_texts)
    if prefix == 'full':
        return texts
    texts = [last_sentence(text) for text in texts]
    if question is not None:
        texts = [question + ' ' + text for text in texts]
    return texts


#: ``uniform_eta=True`` everywhere below means: weight the step's alternatives
#: 1/N instead of eta when a kernel, a risk or an entropy is formed
#: (``--uniform_eta``). It does NOT touch the two other jobs eta has here --
#: breaking a tie toward the likelier alternative (:func:`_argmin_risk`) and
#: naming the argmax a branch rule keeps (:func:`attribute_conditional_beam_step`)
#: -- because those are bookkeeping about the model's belief and not part of
#: the measurement. Passing ``probs=None`` would silently change them too.
def _measure_probs(probs, uniform_eta):
    """The weights a measurement uses: eta, or None (uniform) under the flag."""
    return None if uniform_eta else probs


def _renormalize(probs, n):
    if probs is None:
        eta = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        eta = np.asarray(probs, dtype=np.float64).ravel()
        s = eta.sum()
        eta = eta / s if s > 0 else np.full(n, 1.0 / n)
    return eta


def _gram(X, gamma, role=None, masks=None):
    """The N x N kernel matrix over one step's alternatives.

    ``gamma=None`` gives the cosine kernel (the linear kernel, since the rows
    are unit-norm), a float gives ``rbf_kernel(gamma=gamma)`` -- the same
    convention as ``compute_uncertainty.uq_pipe``. Either way the diagonal is 1, which is what
    makes the self-term of Eq. 10 vanish.

    With ``masks`` (see :func:`step_kernel_masks`) the token-type rules are
    written into the kernel afterwards, for ``role`` 'meaning' or 'attribute' --
    the same ``apply_token_type_masks`` the post-hoc VNE applies, so a masked
    K_M / K_C here is the matrix the post-hoc metrics would have built from
    the same alternatives. None of the rules touches the diagonal.
    """
    if gamma is None:
        K = X @ X.T
    else:
        K = rbf_kernel(X, X, gamma=gamma)
    if masks is None:
        return K
    return _apply_masks(K, role, masks)


def _apply_masks(K, role, masks):
    """``apply_token_type_masks`` with the per-step ``masks`` dict unpacked."""
    if role not in ('meaning', 'attribute'):
        raise ValueError(f"masked kernels need role 'meaning' or 'attribute', got {role!r}")
    return apply_token_type_masks(
        np.asarray(K, dtype=np.float64), role,
        number_mask=masks.get('number_mask'),
        function_mask=masks.get('function_mask'),
        punctuation_mask=masks.get('punctuation_mask'),
        function_mode=masks.get('function_mode') or 'equidistant',
        type_gate=masks.get('type_gate'),
        capitalized_mask=masks.get('capitalized_mask'),
        punctuation_mode=_punctuation_mode(masks))


def _punctuation_mode(masks):
    """A step's punctuation rule; a hand-built dict without one gets the default."""
    return masks.get('punctuation_mode') or DEFAULT_KERNEL_PUNCTUATION


def selectable(masks, n):
    """Which of a step's N alternatives a masked rule may *pick*.

    The function-word block of a masked kernel is not a measurement: every
    entry of a function-word row is overwritten with the constant the mode
    chose (``low``, or the equidistant similarity), so the risk or distance of
    such an alternative is whatever that constant works out to and says nothing
    about the belief. Under ``function_mode='low'`` it is ~0 -- Eq. 10 would
    then emit 'the' at every open gate that lists it. So a function-word
    alternative is never the argmin of Eq. 10 and never enters a branch set;
    it still counts as an *other* alternative i in every content row's risk,
    with its masked similarity, exactly as it does in the masked VNE. When
    every alternative is a function word there is nothing else to choose from
    and all of them are eligible again (the risks tie and eta decides).

    Without masks, or without a usable function mask, everything is eligible.
    """
    if masks is None or masks.get('function_mask') is None:
        return np.ones(n, dtype=bool)
    fw = np.asarray(masks['function_mask'], dtype=bool)
    if fw.shape[0] != n or fw.all() or not fw.any():
        return np.ones(n, dtype=bool)
    return ~fw


def _argmin_risk(risks, eta, eligible=None):
    """argmin over the risks, ties broken toward the likelier alternative.

    Beliefs whose alternatives are embedded identically (a repeated candidate
    text, an encoder that saturates) leave every R_j equal; falling back on
    eta there keeps the rule from silently preferring whichever index numpy
    happens to visit first. ``eligible`` restricts the argmin to a subset of
    alternatives (see :func:`selectable`).
    """
    idx = np.arange(risks.shape[0]) if eligible is None else np.flatnonzero(eligible)
    lo = risks[idx].min()
    tied = idx[np.flatnonzero(risks[idx] <= lo + _EPS)]
    return int(tied[np.argmax(eta[tied])])


def attribute_conditional_risks(ems_meaning_step, ems_attribute_step, probs=None,
                            gamma=DEFAULT_GAMMA, normalize=True, masks=None,
                            gamma_attribute=None, uniform_eta=False):
    """Eq. 10's empirical Bayes risk R_j of every alternative at one step.

        R_j = sum_i eta_i [K_C]_ji (1 - [K_M]_ji)

    The quantity :func:`attribute_conditional_bayes_step` takes the argmin of, on
    its own: the beam decoders charge R_j in their pruning score without also
    needing to know which token the MBR rule would have emitted. See the module
    header for the reading and the bounds -- under the RBF kernel R_j is in
    [0, 1), under the cosine fallback in [-2, 2].

    Parameters
    ----------
    See :func:`attribute_conditional_bayes_step`.

    Returns
    -------
    (N,) ndarray
        R_j of every alternative.
    """
    attribute_gamma = resolve_gamma_attribute(gamma, gamma_attribute)
    M = _unit_rows(ems_meaning_step) if normalize else np.asarray(
        ems_meaning_step, dtype=np.float64)
    C = _unit_rows(ems_attribute_step) if normalize else np.asarray(
        ems_attribute_step, dtype=np.float64)
    if M.ndim == 1:
        M = M[None, :]
    if C.ndim == 1:
        C = C[None, :]
    n = M.shape[0]
    if C.shape[0] != n:
        raise ValueError(f"meaning/attribute counts differ: {n} vs {C.shape[0]}")
    if n == 0:
        raise ValueError("no alternatives to decode from")

    eta = _renormalize(_measure_probs(probs, uniform_eta), n)

    # R = [K_C * (1 - K_M)] eta, i.e. Eq. 10 for every j at once. Both Gram
    # matrices are N x N with N = top_n (tens), so the O(N^2 d) build is the
    # only cost worth naming here.
    K_M = _gram(M, gamma, 'meaning', masks)
    K_C = _gram(C, attribute_gamma, 'attribute', masks)
    return (K_C * (1.0 - K_M)) @ eta


def attribute_conditional_bayes_step(ems_meaning_step, ems_attribute_step, probs=None,
                                 gamma=DEFAULT_GAMMA, normalize=True, masks=None,
                                 gamma_attribute=None, uniform_eta=False):
    """Sample-restricted attribute-conditional MBR choice for one decoding step.

    The argmin of :func:`attribute_conditional_risks`, with ties broken toward the
    likelier alternative and function-word alternatives excluded
    (:func:`selectable`).

    Parameters
    ----------
    ems_meaning_step : (N, d_M) array
        Meaning-encoder embeddings m_j of the N alternative sub-sequences
        A = {y_t^j o y_<t} at the current step.
    ems_attribute_step : (N, d_C) array
        Attribute-encoder embeddings c_j of the same alternatives.
    probs : (N,) array-like, optional
        Top-N token probabilities; re-normalized to eta internally.
        Uniform weights if None.
    gamma : float or None, optional
        RBF bandwidth of K_M, and of K_C unless ``gamma_attribute`` is set; None
        selects the cosine kernel instead. Default ``DEFAULT_GAMMA``.
    normalize : bool, optional
        L2-normalize the embedding rows, which puts every encoder on the same
        distance scale and so makes one ``gamma`` mean the same thing across
        runs. Default True.
    masks : dict, optional
        This step's token-type masks (:func:`step_kernel_masks`), written into
        K_M and K_C before the risk is formed. Function-word alternatives are
        then excluded from the argmin (:func:`selectable`), though their
        (masked) similarity still enters every other alternative's risk. None
        (default) leaves both kernels to the encoders.
    gamma_attribute : float, 'cos' or None, optional
        K_C's own width (:func:`resolve_gamma_attribute`). None (default) ties it
        to ``gamma``.

    Returns
    -------
    dict with
        'chosen_idx' : int          index j* of the emitted alternative
        'risk'       : float        minimum empirical Bayes risk R_{j*}
        'risks'      : (N,) array   the empirical Bayes risk R_j of every
                                    alternative (Eq. 10)
    """
    risks = attribute_conditional_risks(ems_meaning_step, ems_attribute_step,
                                    probs=probs, gamma=gamma,
                                    normalize=normalize, masks=masks,
                                    gamma_attribute=gamma_attribute,
                                    uniform_eta=uniform_eta)
    n = risks.shape[0]
    # The real belief, whatever the risk was weighted by: this only breaks ties.
    eta = _renormalize(probs, n)
    j_star = _argmin_risk(risks, eta, selectable(masks, n))
    return {'chosen_idx': j_star, 'risk': float(risks[j_star]), 'risks': risks}


def mbr_mean_meaning_step(ems_meaning_step, probs=None, gamma=DEFAULT_GAMMA,
                          normalize=True, masks=None, uniform_eta=False):
    """Original (unconditional) MBR over the meaning space, for one step.

    Drops the attribute gate of Eq. 10 -- K_C = 1 -- and keeps the meaning kernel
    alone, so the empirical Bayes risk of alternative j is

        R_j = sum_i eta_i (1 - [K_M]_ji),

    i.e. the classical consensus MBR rule "emit the candidate whose meaning
    the rest of the belief agrees with most". Under the cosine fallback this
    is the familiar mean-embedding form, R_j = 1 - <m_j, mu> with
    mu = sum_i eta_i m_i, which the function is named after; the RBF kernel
    has no such closed form and the Gram matrix is used directly. This is the
    baseline the attribute-conditional rule of Section 4.2 extends: one embedding
    space instead of two, and an uncertainty signal that measures only how far
    the meanings spread, with no attribute structure to say whether that spread is
    about the same thing.

    Parameters
    ----------
    ems_meaning_step : (N, d_M) array
        Meaning-encoder embeddings m_j of the N alternative sub-sequences at
        the current step.
    probs : (N,) array-like, optional
        Top-N token probabilities; re-normalized to eta internally. Uniform
        weights if None.
    gamma : float or None, optional
        RBF bandwidth of the meaning kernel; None selects the cosine kernel.
        Default ``DEFAULT_GAMMA``.
    normalize : bool, optional
        L2-normalize the embedding rows. Default True.
    masks : dict, optional
        This step's token-type masks (:func:`step_kernel_masks`), written into
        K_M with ``role='meaning'``; function-word alternatives are then
        excluded from the argmin (:func:`selectable`). Default None.

    Returns
    -------
    dict with
        'chosen_idx' : int          index j* of the emitted alternative
        'risk'       : float        minimum empirical Bayes risk R_{j*}
        'risks'      : (N,) array   the empirical Bayes risk R_j of every
                                    alternative
    """
    M = _unit_rows(ems_meaning_step) if normalize else np.asarray(
        ems_meaning_step, dtype=np.float64)
    if M.ndim == 1:
        M = M[None, :]
    n = M.shape[0]
    if n == 0:
        raise ValueError("no alternatives to decode from")

    eta = _renormalize(probs, n)

    risks = 1.0 - _gram(M, gamma, 'meaning', masks) @ _renormalize(
        _measure_probs(probs, uniform_eta), n)

    j_star = _argmin_risk(risks, eta, selectable(masks, n))
    return {'chosen_idx': j_star, 'risk': float(risks[j_star]), 'risks': risks}


def attribute_conditional_bayes_decode(ems_meaning, ems_attribute, probs=None,
                                   gamma=DEFAULT_GAMMA, normalize=True,
                                   masks=None, gamma_attribute=None,
                                   uniform_eta=False):
    """Trajectory-level wrapper, mirroring compute_vne_across_subsequences.

    Parameters
    ----------
    ems_meaning, ems_attribute : list of (N_t, d) arrays
        Per-step alternative embeddings from the meaning and attribute encoders.
    probs : list of (N_t,) arrays, optional
        Per-step top-N probabilities. Uniform per step if None.
    gamma : float or None, optional
        RBF bandwidth of K_M, and of K_C unless ``gamma_attribute`` is set; None
        selects the cosine kernel. Default ``DEFAULT_GAMMA``.
    masks : list of dict, optional
        Per-step token-type masks (:func:`step_kernel_masks`). None per step
        if None.
    gamma_attribute : float, 'cos' or None, optional
        K_C's own width (:func:`resolve_gamma_attribute`); None ties it to ``gamma``.

    Returns
    -------
    chosen_ids : list of int
        Sample-restricted MBR choice j* per decoding step.
    risks : list of float
        Minimum empirical Bayes risk R_{j*} per step -- the task-aware
        uncertainty estimate accompanying each emitted token.
    steps : list of dict
        Full per-step results of attribute_conditional_bayes_step, in case the
        per-alternative risks are needed downstream (e.g. for intervention
        during generation).
    """
    if probs is None:
        probs = [None] * len(ems_meaning)
    if masks is None:
        masks = [None] * len(ems_meaning)

    chosen_ids, risks, steps = [], [], []
    for ems_m_step, ems_c_step, probs_step, masks_step in zip(
            ems_meaning, ems_attribute, probs, masks):
        res = attribute_conditional_bayes_step(ems_m_step, ems_c_step,
                                           probs=probs_step, gamma=gamma,
                                           normalize=normalize, masks=masks_step,
                                           gamma_attribute=gamma_attribute,
                                           uniform_eta=uniform_eta)
        chosen_ids.append(res['chosen_idx'])
        risks.append(res['risk'])
        steps.append(res)
    return chosen_ids, risks, steps


# ---------------------------------------------------------------------------
# Attribute-aware MBR (``--decoding_strategy mbr_attr`` / ``cond_beam_attr``)
#
# Eq. 10 is small for two different reasons. Either the alternatives that
# make j's attribute agree with j about its meaning, or no alternative makes j's
# attribute at all ([K_C]_ji ~ 0 for every i). Only the first is agreement. The
# second is what the argmin kept picking on the bios runs: under the
# cross-low type gate a punctuation piece has [K_C] = 0.001 to every content
# alternative, so its risk is ~0 and it is emitted wherever the entropy gate
# opens.
#
# Dividing by the attribute mass the sum was taken over separates the two
# (a = K_C, m = K_M):
#
#   R_j = sum_{i != j} w_i a_ji (1 - m_ji) / sum_{i != j} w_i a_ji,
#
# with w = eta, or 1 under ``weighted=False``. This is the (w a)-weighted mean
# meaning distance from j to the *other* alternatives. The scale of a cancels
# and only its shape across i is left, so a punctuation piece whose a is the
# same constant to every content alternative gets its mean meaning distance
# to them rather than ~0.
#
# The self-term is left out of both sums. In the numerator it is 0 anyway
# (m_jj = 1). In the denominator a_jj = 1 would add w_j, which pulls an
# isolated alternative's risk back to 0 and, when weighted, gives a likely
# alternative a discount the others did not grant it. Without it, eta_j
# only enters through ties, as in Eq. 10.
#
# ``include_self=True`` puts it back into both sums, i=j included:
#
#   R_j = sum_i w_i a_ji (1 - m_ji) / sum_i w_i a_ji
#       = (numerator above) / (w_j + denominator above),
#
# since the numerator's self-term is still exactly 0. That is Eq. 10 divided
# by j's *whole* attribute mass [K_C w]_j, so under eta weighting
# R_j = R_cond[j] / (eta_j + sum_{i != j} eta_i a_ji). The two effects above
# are then what it does: an alternative nobody shares an attribute with gets
# R ~ 0 rather than +inf (or its mean meaning distance under the masks'
# 0.001), and a likely alternative gets a discount that grows with eta_j.
# The denominator is at least w_j, so +inf is left only for a w_j that is
# itself 0 with no shared attribute either. ``sem_beam`` uses this reading by
# default (``DEFAULT_SEM_BEAM_ATTR_SELF``); ``mbr_attr`` and
# ``cond_beam_attr`` keep the self-term out.
#
# The mean is undefined where the denominator is 0: a single alternative, or
# other alternatives whose weight or attribute similarity is exactly 0 (an eta
# that underflowed, an RBF past exp(-745), a clipped cosine). Such an
# alternative makes no attribute anyone else makes, so its risk is +inf. The
# argmin never picks it while a finite risk is left, and a step where every
# risk is inf falls back on the likeliest alternative. The token-type masks
# write 0.001, never 0, so they never trigger it.
#
# A weighted mean needs non-negative weights. The RBF kernel and every mask
# value already are, the cosine fallback is not, so there a is clipped at 0:
# an opposed attribute counts as no shared attribute rather than a negative one.
#
# The masks decide what "the others that make j's attribute" are, and two rules
# matter here. Number pairs (and, under the name rule, different names) are
# written attribute-high / meaning-low, so competing values dispute each other and
# score high -- the reading the rule is for. Punctuation pairs are low in both
# kernels under the decoding default (``--kernel_punctuation low``), so a
# punctuation piece has the same low attribute similarity to every other
# alternative and its risk is its mean meaning distance to them. Under
# ``--kernel_punctuation high`` (the post-hoc rule) a punctuation pair is
# high in *both* kernels instead: with two or more punctuation alternatives
# each one's attribute mass is then dominated by the others at meaning distance
# ~0, and its risk is small again.
#
# ``cond_beam_attr`` reads the same quantity the other way round, as the
# 'diverse' branch set reads Eq. 10's summand: the alternatives with the
# *largest* R_j are the most disputed readings of an attribute the others share.
# An inf there is no reading of a shared attribute at all, so it is never ranked.
# ---------------------------------------------------------------------------

def _paired_rows(ems_meaning_step, ems_attribute_step, normalize):
    """(M, C) as 2-D float arrays, L2-normalized under ``normalize``."""
    rows = []
    for X in (ems_meaning_step, ems_attribute_step):
        X = _unit_rows(X) if normalize else np.asarray(X, dtype=np.float64)
        rows.append(X[None, :] if X.ndim == 1 else X)
    M, C = rows
    if C.shape[0] != M.shape[0]:
        raise ValueError(f"meaning/attribute counts differ: {M.shape[0]} vs {C.shape[0]}")
    if M.shape[0] == 0:
        raise ValueError("no alternatives to decode from")
    return M, C


def attribute_aware_risks(ems_meaning_step, ems_attribute_step, probs=None,
                          gamma=DEFAULT_GAMMA, normalize=True, masks=None,
                          gamma_attribute=None, weighted=True, uniform_eta=False,
                          include_self=False):
    """The attribute-normalized Bayes risk of every alternative.

        R_j = sum_{i != j} w_i [K_C]_ji (1 - [K_M]_ji) / sum_{i != j} w_i [K_C]_ji

    or, under ``include_self``, the same with i = j in both sums. See the
    section header above for the reading, the self-term and the inf
    convention.

    Parameters
    ----------
    ems_meaning_step, ems_attribute_step : (N, d) arrays
        Meaning and attribute embeddings of the step's N alternatives.
    probs : (N,) array-like, optional
        Top-N probabilities, re-normalized to eta. Uniform if None. Unused
        under ``weighted=False``.
    gamma : float or None, optional
        RBF bandwidth of K_M, and of K_C unless ``gamma_attribute`` is set; None
        selects the cosine kernel. Default ``DEFAULT_GAMMA``.
    normalize : bool, optional
        L2-normalize the embedding rows. Default True.
    masks : dict, optional
        This step's token-type masks (:func:`step_kernel_masks`), written into
        K_M and K_C by role before anything else. Default None.
    gamma_attribute : float, 'cos' or None, optional
        K_C's own width (:func:`resolve_gamma_attribute`); None ties it to ``gamma``.
    weighted : bool, optional
        Weight the other alternatives by eta (default). False weights them
        uniformly, so the risk is a property of the kernels alone.
    include_self : bool, optional
        Keep the i = j term in both sums (``sem_beam``'s default). False
        (default here) leaves it out, as ``mbr_attr`` and ``cond_beam_attr``
        do.

    Returns
    -------
    (N,) ndarray
        R_j, in [0, 1) under the RBF kernel ([0, 2] under the cosine one), and
        +inf where the denominator is 0.
    """
    attribute_gamma = resolve_gamma_attribute(gamma, gamma_attribute)
    M, C = _paired_rows(ems_meaning_step, ems_attribute_step, normalize)
    n = M.shape[0]
    w = (_renormalize(_measure_probs(probs, uniform_eta), n) if weighted
         else np.ones(n))

    K_M = _gram(M, gamma, 'meaning', masks)
    A = np.clip(_gram(C, attribute_gamma, 'attribute', masks), 0.0, None)
    if not include_self:
        np.fill_diagonal(A, 0.0)
    den = A @ w
    num = (A * (1.0 - K_M)) @ w

    risks = np.full(n, np.inf)
    shared = den > 0
    risks[shared] = num[shared] / den[shared]
    return risks


def attribute_aware_bayes_step(ems_meaning_step, ems_attribute_step, probs=None,
                               gamma=DEFAULT_GAMMA, normalize=True, masks=None,
                               gamma_attribute=None, weighted=True,
                               uniform_eta=False):
    """Attribute-aware MBR choice for one decoding step (``mbr_attr``).

    The argmin of :func:`attribute_aware_risks`, with the same tie-break
    toward the likelier alternative and the same function-word exclusion
    (:func:`selectable`) as :func:`attribute_conditional_bayes_step`. Ties are
    broken by eta under ``weighted=False`` too; that includes the step where
    every risk is inf, which therefore emits the likeliest eligible
    alternative.

    Parameters
    ----------
    See :func:`attribute_aware_risks`.

    Returns
    -------
    dict with
        'chosen_idx' : int          index j* of the emitted alternative
        'risk'       : float        R_{j*} (inf when every risk was)
        'risks'      : (N,) array   R_j of every alternative
    """
    risks = attribute_aware_risks(ems_meaning_step, ems_attribute_step, probs=probs,
                                  gamma=gamma, normalize=normalize, masks=masks,
                                  gamma_attribute=gamma_attribute, weighted=weighted,
                                  uniform_eta=uniform_eta)
    n = risks.shape[0]
    # The real belief, whatever the risk was weighted by: this only breaks ties.
    eta = _renormalize(probs, n)
    j_star = _argmin_risk(risks, eta, selectable(masks, n))
    return {'chosen_idx': j_star, 'risk': float(risks[j_star]), 'risks': risks}


# ---------------------------------------------------------------------------
# Token-type kernel masks (``--kernel_masks``)
#
# The post-hoc VNE does not read the encoders' kernels raw: a step's
# alternatives are typed off their token strings (utils.token_types) and the
# kernel entries the types decide are overwritten before the entropy is taken
# -- two different numbers are one attribute (K_C high) with different values (K_M
# low), punctuation pairs are identical, function words carry no attribute and are
# placed at a constant similarity (``function_mode``), and optionally a
# cross-type gate on K_C (``type_gate``) and a name rule (``name_mask``) on
# both. ``apply_token_type_masks`` in uncertainty.vne is the single
# implementation; the decoders here call it on their own K_M / K_C, so a
# masked decoding run and a masked post-hoc analysis agree on the matrices --
# with one deliberate exception, the punctuation rule (``punctuation``).
#
# Post-hoc, a punctuation pair is one attribute with one meaning (high / high), so
# ',' vs '.' adds no uncertainty. At decoding time that same pair shields
# punctuation from the rules that act on the kernels: under 'mbr_attr' each
# punctuation piece's attribute mass is the other one at meaning distance 0, so its
# risk is ~0 and it is emitted. The decoders therefore write punctuation pairs
# low / low by default -- separate attributes, separate meanings, in both kernels
# and past the type gate's within-type high. ``punctuation='high'`` restores
# the post-hoc rule, which is what every decoding run before the option used.
#
# What is new at decoding time is that the kernels are *acted on*, not only
# measured, and the function-word block is where that matters: it is a
# constant written over the row, so the risk / distance of a function-word
# alternative is that constant and not a measurement (under 'low' it is ~0,
# which would make 'the' the argmin of Eq. 10 wherever it appears). Hence
# ``selectable``: function-word alternatives contribute to the other rows'
# risks with their masked similarity, exactly as in the masked VNE, but are
# not eligible to be emitted by the MBR rules or promoted into a branch set.
# The entropy gate H(M | C) reads the full masked kernels, function-word rows
# included, since that is the quantity the post-hoc masks were designed for.
# The argmax slot of ``cond_beam`` (``keep_argmax``) is untouched by any of
# this: a likely function word still gets its beam.
# ---------------------------------------------------------------------------

#: Function-word modes the masks understand (``'low'`` / ``'equidistant'``,
#: from uncertainty.vne); None switches the masks off altogether.
KERNEL_MASK_MODES = (None,) + tuple(FUNCTION_MODES)

#: What a punctuation pair gets in both kernels (``--kernel_punctuation``):
#: ``'low'`` (the decoding default) or ``'high'`` (the post-hoc rule, and every
#: decoding run before the option; a stored ``kernel_masks`` dict without a
#: 'punctuation' key is one of those).
KERNEL_PUNCTUATION_MODES = tuple(PUNCTUATION_MODES)
DEFAULT_KERNEL_PUNCTUATION = 'low'


def kernel_mask_config(function_mode=None, type_gate=None, name_mask=None,
                       punctuation=DEFAULT_KERNEL_PUNCTUATION):
    """The kernel-mask setting of a run as one dict, or None when masking is off.

    Mirrors the ``targeted`` / ``type_gate`` / ``name_mask`` keys of a post-hoc
    VNE metric spec and their validity rules: the type gate and the name rule
    both read the token-type masks, so either needs a ``function_mode``.

    Parameters
    ----------
    function_mode : str or None
        How the function-word block is written: ``'low'`` (pushed away from
        everything) or ``'equidistant'`` (on the circumsphere of the content
        alternatives). None (default) applies no mask at all.
    type_gate : str or None
        ``'cross-low'`` sets every cross-type pair of the *attribute* kernel low
        and every within-type pair high (see ``TYPE_GATES``). Default None.
    name_mask : str or None
        ``'hard'`` applies the name / title rule to both kernels (see
        ``NAME_MASKS``). Default None.
    punctuation : str, optional
        What a pair of punctuation alternatives gets in both kernels:
        ``'low'`` (default) or ``'high'``, the post-hoc rule. See
        ``KERNEL_PUNCTUATION_MODES``. Ignored while the masks are off.

    Returns
    -------
    dict with the four keys, or None.
    """
    if punctuation not in KERNEL_PUNCTUATION_MODES:
        raise ValueError(f"punctuation must be one of {KERNEL_PUNCTUATION_MODES}, "
                         f"got {punctuation!r}")
    if function_mode is None:
        if type_gate is not None or name_mask is not None:
            raise ValueError("type_gate / name_mask read the token-type masks: "
                             "set function_mode to one of "
                             f"{FUNCTION_MODES} to switch them on.")
        return None
    if function_mode not in FUNCTION_MODES:
        raise ValueError(f"function_mode must be None or one of {FUNCTION_MODES}, "
                         f"got {function_mode!r}")
    if type_gate not in TYPE_GATES:
        raise ValueError(f"type_gate must be one of {TYPE_GATES}, got {type_gate!r}")
    if name_mask not in NAME_MASKS:
        raise ValueError(f"name_mask must be one of {NAME_MASKS}, got {name_mask!r}")
    return {'function_mode': function_mode, 'type_gate': type_gate,
            'name_mask': name_mask, 'punctuation': punctuation}


def step_kernel_masks(config, token_strs, decoded=None, prefix=None, s_index=None):
    """The ``masks`` dict of one decoding step, from its top-N token strings.

    The same builders the post-hoc pipeline runs over a stored step
    (``build_token_type_masks`` / ``build_capitalized_ids``), fed the same
    fields: the raw token strings (word-boundary markers intact -- these decide
    whether a piece starts a word, which the function-word and name rules
    need), the decoded candidate sequences (the fallback for tokenizers whose
    pieces carry no marker), the decoded prefix (the sentence-start check of
    the name rule) and the step index (step 0 is always a sentence start).

    Parameters
    ----------
    config : dict or None
        :func:`kernel_mask_config`. None returns None, so callers can pass the
        run's setting through unconditionally.
    token_strs : list of str
        ``tokenizer.convert_ids_to_tokens`` of the step's N candidate ids.
    decoded : list of str, optional
        The N candidate texts (prefix + candidate, decoded).
    prefix : str, optional
        The decoded text before the step.
    s_index : int, optional
        Position of the step in the answer.

    Returns
    -------
    dict with 'number_mask', 'function_mask', 'punctuation_mask' ((N,) bool
    arrays), 'capitalized_mask' ((N,) int ids, or None unless ``name_mask``
    is set), 'function_mode', 'type_gate', 'name_mask' and 'punctuation_mode'
    (the config's 'punctuation') -- or None.
    """
    if config is None:
        return None
    step = {'alternative_tokens_str': list(token_strs),
            'alternative_sequence_decoded': None if decoded is None else list(decoded),
            'prev_seq_decoded': prefix}
    number_mask, function_mask, punctuation_mask = build_token_type_masks(step, s_index)
    n = len(step['alternative_tokens_str'])
    if number_mask is None:
        # No token strings at all: nothing to type, every alternative content.
        number_mask = function_mask = punctuation_mask = np.zeros(n, dtype=bool)
    capitalized = None
    if config.get('name_mask') is not None:
        capitalized = build_capitalized_ids(step, s_index)
        if capitalized is None:
            capitalized = np.full(n, -1, dtype=np.int64)
    return {'number_mask': number_mask, 'function_mask': function_mask,
            'punctuation_mask': punctuation_mask, 'capitalized_mask': capitalized,
            'function_mode': config['function_mode'],
            'type_gate': config.get('type_gate'),
            'name_mask': config.get('name_mask'),
            'punctuation_mode': config.get('punctuation') or DEFAULT_KERNEL_PUNCTUATION}


# ---------------------------------------------------------------------------
# Attribute-conditional beam expansion (``--decoding_strategy cond_beam``)
#
# The MBR rules above collapse a step's belief to one token. Beam search does
# not have to: it can carry several continuations forward and let the sequence
# score settle between them later. What it lacks is a reason to branch *here*
# rather than everywhere, and a rule for which alternatives are worth a beam.
# Both come from the same two embedding spaces Eq. 10 uses:
#
#   when to branch  the attribute-conditional VNE H(M | C) = H(M, C) - H(C) over
#                   the step's alternatives -- the post-hoc 'soft' conditional
#                   entropy of ``compute_vne_across_subsequences``, computed on
#                   the top-N view instead of on a finished answer. It is high
#                   exactly where the belief has settled on an attribute but not on
#                   what to say about it, which is where a second hypothesis
#                   can still help; where it is low the alternatives disagree
#                   about the attribute itself (or agree about everything), and
#                   spending a beam on them buys paraphrases.
#
#   what to branch  the most probable alternative (under ``keep_argmax``), plus
#   into            a set chosen by ``branch_mode`` -- the two constructions
#                   are mirror images of each other:
#
#                   'central' (the default) keeps the alternatives that sit in
#                   the middle of the meaning cloud: d_j = sum_{i != j}
#                   (1 - [K_M]_ji), the total meaning distance from j to every
#                   other alternative, kept when it is below a threshold. A
#                   meaning outlier is dropped, so the *extra* beams go to
#                   consensus continuations rather than to the tail.
#
#                   'diverse' keeps the top-N alternatives by the
#                   attribute-conditional dispersion d_j = sum_{i != j} [K_C]_ji
#                   (1 - [K_M]_ji) instead -- the very summand Eq. 10 is built
#                   from, unweighted. It is large for an alternative that
#                   makes the *same attribute* as the rest of the belief and yet
#                   means something else by it, so the branch set is the
#                   maximally meaning-diverse reading of one attribute rather than
#                   its consensus. Where 'central' hands the search
#                   paraphrases of what the belief agrees on, this hands it
#                   the genuine disagreements, and leaves the pruning score to
#                   settle between them. The attribute gate is what keeps that
#                   from degenerating into "branch into the tail": an
#                   alternative about something else entirely has
#                   [K_C]_ji ~ 0 and scores low however far its meaning sits.
#
#                   The argmax keeps its slot under either construction, which
#                   is what makes the branching additive: the token the model
#                   wanted to emit stays in the search, and a promoted
#                   alternative has to out-score it over the rest of the
#                   sequence to displace it.
#
# Both quantities read the same kernels as Eq. 10 and take the same ``gamma``.
# Neither touches the pruning score, which stays ``sum log p - lambda sum R_j``
# whatever the branch set was built from.
# ---------------------------------------------------------------------------

#: Conditional-VNE gate above which a step is worth branching at. H(M | C) is
#: normalized by log N inside ``vne`` (see ``scale_entropy``), so this number
#: means the same thing at every ``top_n`` -- but what counts as "high" still
#: depends on the encoders, so treat it as the starting point of a sweep rather
#: than a calibrated constant.
DEFAULT_COND_VNE_THRESHOLD = 0.1

#: Entropy pre-gate of ``sem_beam``: a hypothesis whose top-N entropy is at or
#: below this is charged nothing and skips the encoders.
#:
#: For the *lambda* term it is a cost control rather than a second threshold,
#: because H(M | C) is bounded by that same normalized entropy -- a peaked eta
#: cannot hide a large conditional dispersion -- so a skipped step's cost was at
#: most this.
#:
#: That argument does **not** extend to the *rho* term, and the flag is a
#: blunter instrument there. R_j is bounded by 1 - eta_j, so at a peaked step it
#: is near 0 only for the dominant alternative; the others approach 1, and the
#: spread the step would have charged across its candidates is close to the full
#: range (measured: argmax 0.03 vs others 0.86 at a normalized entropy of 0.09).
#: The attribute-normalized 'attr' risk without its self-term divides eta_j out
#: altogether, so it has no relation to the entropy at all; with it (sem_beam's
#: default, ``DEFAULT_SEM_BEAM_ATTR_SELF``) it is bounded by 1 - eta_j like
#: Eq. 10 and shows the same spread. Skipping charges 0 to *every* candidate and
#: erases that spread. Under 'agree' the loss is mild, since at a peaked step
#: -rho R only reinforces what log p already prefers; under 'diverse' it
#: disables the mechanism exactly where it would act, on the confident steps.
#: So a rho run -- and any run with ``risk_kind='attr'`` -- wants this at or
#: near 0. Much lower than
#: ``_generate_stepwise``'s 0.8 default: there the gate decides which token is
#: emitted, here it only decides what a step is charged.
DEFAULT_SEM_BEAM_ENTROPY_THRESHOLD = 0.1

#: Branch-set constructions ``attribute_conditional_beam_step`` understands.
#: 'central' ranks the alternatives by the total meaning distance d_j and keeps
#: the smallest (the meaning consensus); 'diverse' ranks them by the
#: attribute-conditional dispersion d_j = sum_{i != j} [K_C]_ji (1 - [K_M]_ji) and
#: keeps the largest (the maximally meaning-diverse readings of a shared
#: attribute). The two differ in the quantity, in the direction, and in what the
#: cutoff means -- see ``attribute_conditional_beam_step``.
BRANCH_MODES = ('central', 'diverse')

#: The construction the strategy has always used, so an unset flag decodes as
#: before.
DEFAULT_BRANCH_MODE = 'central'

#: The branch set of ``--decoding_strategy cond_beam_attr``: the top-N
#: alternatives by the attribute-aware risk (:func:`attribute_aware_risks`),
#: largest first. ``attribute_conditional_beam_step`` accepts it, but it is not a
#: ``--cond_beam_branch_mode`` choice: that strategy also scores and records
#: with the same risk, so it is a strategy of its own rather than a branch set
#: for 'cond_beam'.
ATTR_BRANCH_MODE = 'attr'


def _kernel_fn(gamma):
    """The kernel of ``_gram``, as the ``kernel(X, Y)`` callable ``vne`` wants."""
    if gamma is None:
        return lambda x, y: cosine_similarity(x, y)
    return lambda x, y: rbf_kernel(x, y, gamma=gamma)


def meaning_distance_sums(ems_meaning_step, gamma=DEFAULT_GAMMA, normalize=True,
                          masks=None):
    """Total meaning distance from each alternative to all the others.

        d_j = sum_{i != j} (1 - [K_M]_ji)

    with the same meaning kernel Eq. 10 uses. The self-term is excluded
    explicitly rather than left to cancel, so the sum runs over N - 1 terms and
    d_j lands in [0, N - 1] under the RBF kernel: near 0 for an alternative
    every other one agrees with, near N - 1 for a meaning outlier.

    Parameters
    ----------
    ems_meaning_step : (N, d_M) array
        Meaning-encoder embeddings of the step's N alternatives.
    gamma : float or None, optional
        RBF bandwidth; None selects the cosine kernel. Default ``DEFAULT_GAMMA``.
    normalize : bool, optional
        L2-normalize the embedding rows. Default True.
    masks : dict, optional
        This step's token-type masks (:func:`step_kernel_masks`), written into
        K_M with ``role='meaning'``. Default None.

    Returns
    -------
    (N,) ndarray
        d_j for every alternative.
    """
    M = _unit_rows(ems_meaning_step) if normalize else np.asarray(
        ems_meaning_step, dtype=np.float64)
    if M.ndim == 1:
        M = M[None, :]
    D = 1.0 - _gram(M, gamma, 'meaning', masks)
    np.fill_diagonal(D, 0.0)
    return D.sum(axis=1)


def attribute_dispersion_sums(ems_meaning_step, ems_attribute_step, gamma=DEFAULT_GAMMA,
                          normalize=True, masks=None, gamma_attribute=None):
    """Attribute-gated meaning dispersion of each alternative.

        d_j = sum_{i != j} [K_C]_ji (1 - [K_M]_ji)

    the summand of Eq. 10 with the belief weights dropped: an unweighted sum
    instead of the eta-expectation R_j. Read it as "how much meaning
    disagreement does alternative j carry, counting only the alternatives that
    make its attribute". The attribute kernel is what separates it from
    :func:`meaning_distance_sums`, which sums the same meaning distances
    ungated: an alternative that is far from the rest because it is *about*
    something else has [K_C]_ji ~ 0 and lands near 0 here, while one that
    stakes a different meaning on a shared attribute lands high. That is the
    ranking ``branch_mode='diverse'`` branches on.

    Dropping eta is deliberate and is what makes this a diversity criterion
    rather than a second copy of the risk. The eta-weighted version is R_j,
    which the pruning score already charges (``cond_beam_risk_weight``); if
    the branch set were ranked by it too, the two would agree by construction
    and the search would only ever be offered what it was already going to
    prefer. Unweighted, the branch set is chosen by the geometry of the belief
    and the *score* decides how probable a disagreement has to be to survive.

    Under the RBF kernel every term is in [0, 1), so d_j lands in [0, N - 1]
    exactly as ``meaning_distance_sums`` does; under the cosine fallback
    [K_C]_ji goes negative for opposed attributes and the sum is unbounded below,
    same caveat as Eq. 10's.

    Parameters
    ----------
    ems_meaning_step, ems_attribute_step : (N, d) arrays
        Meaning and attribute embeddings of the step's N alternatives.
    gamma : float or None, optional
        RBF bandwidth of K_M, and of K_C unless ``gamma_attribute`` is set; None
        selects the cosine kernel. Default ``DEFAULT_GAMMA``.
    normalize : bool, optional
        L2-normalize the embedding rows. Default True.
    masks : dict, optional
        This step's token-type masks (:func:`step_kernel_masks`), written into
        K_M and K_C by role. Default None.
    gamma_attribute : float, 'cos' or None, optional
        K_C's own width (:func:`resolve_gamma_attribute`); None ties it to ``gamma``.

    Returns
    -------
    (N,) ndarray
        d_j for every alternative.
    """
    attribute_gamma = resolve_gamma_attribute(gamma, gamma_attribute)
    M = _unit_rows(ems_meaning_step) if normalize else np.asarray(
        ems_meaning_step, dtype=np.float64)
    C = _unit_rows(ems_attribute_step) if normalize else np.asarray(
        ems_attribute_step, dtype=np.float64)
    if M.ndim == 1:
        M = M[None, :]
    if C.ndim == 1:
        C = C[None, :]
    if C.shape[0] != M.shape[0]:
        raise ValueError(f"meaning/attribute counts differ: {M.shape[0]} vs {C.shape[0]}")
    D = _gram(C, attribute_gamma, 'attribute', masks) * (1.0 - _gram(M, gamma, 'meaning', masks))
    # The self-term vanishes on its own (K_M[j, j] = 1 for both kernels on unit
    # rows), but zeroing it keeps the sum over N - 1 terms even when an encoder
    # returns a row that is not quite unit-norm under ``normalize=False``.
    np.fill_diagonal(D, 0.0)
    return D.sum(axis=1)


def attribute_conditional_vne_step(ems_meaning_step, ems_attribute_step, probs=None,
                               gamma=DEFAULT_GAMMA, normalize=True,
                               norm_mode='selection', masks=None,
                               gamma_attribute=None, uniform_eta=False):
    """H(M | C) over one decoding step's alternatives.

    The 'soft' conditional VNE of ``compute_vne_across_subsequences``, applied
    to a live top-N view: the joint entropy of the elementwise product kernel
    K_M * K_C minus the entropy of the attribute kernel K_C alone,

        H(M | C) = H(M, C) - H(C),

    both taken over the eta-weighted kernel D K D and divided by log N by
    ``vne``'s ``scale_entropy``, which is what makes the difference comparable
    across steps and across ``top_n``. This calls the same
    ``uncertainty.vne.vne`` the post-hoc metrics do, so a decoding
    run and an analysis of it cannot drift apart. Without ``masks`` the
    token-type masks are off and the alternatives are plain candidate texts;
    with them, ``vne`` applies the same rules to K_M and K_C it applies
    post-hoc (function-word rows included -- the gate is a measurement).

    Parameters
    ----------
    ems_meaning_step, ems_attribute_step : (N, d) arrays
        Meaning and attribute embeddings of the step's alternatives.
    probs : (N,) array-like, optional
        Top-N probabilities, re-normalized to eta internally. Uniform if None.
    gamma : float or None, optional
        RBF bandwidth of K_M, and of K_C unless ``gamma_attribute`` is set; None
        selects the cosine kernel.
    normalize : bool, optional
        L2-normalize the embedding rows. Default True.
    norm_mode : str, optional
        ``vne``'s kernel normalization: 'selection' weights the kernel by eta,
        'sampling' divides by N. Default 'selection', which is what the
        post-hoc specs use when per-alternative probabilities exist.
    masks : dict, optional
        This step's token-type masks (:func:`step_kernel_masks`). Default None.
    gamma_attribute : float, 'cos' or None, optional
        K_C's own width (:func:`resolve_gamma_attribute`), used for H(C) and for
        the attribute factor of H(M, C) -- ``vne``'s ``kernel_attribute``, as the
        post-hoc ``gamma_attribute`` spec key sets it. None ties it to ``gamma``.

    Returns
    -------
    dict with 'cond_vne', 'vne_joint' and 'vne_attribute' floats.
    """
    kernel_attribute = _kernel_fn(resolve_gamma_attribute(gamma, gamma_attribute))
    M = _unit_rows(ems_meaning_step) if normalize else np.asarray(
        ems_meaning_step, dtype=np.float64)
    C = _unit_rows(ems_attribute_step) if normalize else np.asarray(
        ems_attribute_step, dtype=np.float64)
    if M.ndim == 1:
        M = M[None, :]
    if C.ndim == 1:
        C = C[None, :]
    if C.shape[0] != M.shape[0]:
        raise ValueError(f"meaning/attribute counts differ: {M.shape[0]} vs {C.shape[0]}")
    if M.shape[0] == 0:
        raise ValueError("no alternatives to decode from")

    eta = _renormalize(_measure_probs(probs, uniform_eta), M.shape[0])
    kernel = _kernel_fn(gamma)
    mask_kw = {} if masks is None else dict(
        number_mask=masks.get('number_mask'),
        function_mask=masks.get('function_mask'),
        punctuation_mask=masks.get('punctuation_mask'),
        function_mode=masks.get('function_mode') or 'equidistant',
        type_gate=masks.get('type_gate'),
        capitalized_mask=masks.get('capitalized_mask'),
        punctuation_mode=_punctuation_mode(masks))

    # A single alternative has no dispersion to measure; vne() returns (0, 0)
    # there, so the difference is 0 and the gate stays shut, which is right.
    vne_joint, _ = vne(M, kernel=kernel, mode=norm_mode, probs=eta, Y2=C,
                       kernel_attribute=kernel_attribute, **mask_kw)
    vne_attribute, _ = vne(C, kernel=kernel, mode=norm_mode, probs=eta, role='attribute',
                       kernel_attribute=kernel_attribute, **mask_kw)
    return {'cond_vne': float(vne_joint) - float(vne_attribute),
            'vne_joint': float(vne_joint),
            'vne_attribute': float(vne_attribute)}


def attribute_conditional_beam_step(ems_meaning_step, ems_attribute_step, probs=None,
                                gamma=DEFAULT_GAMMA,
                                vne_threshold=DEFAULT_COND_VNE_THRESHOLD,
                                distance_threshold=None, max_branch=None,
                                keep_argmax=True, normalize=True,
                                norm_mode='selection',
                                branch_mode=DEFAULT_BRANCH_MODE, masks=None,
                                gamma_attribute=None, attr_weighted=True,
                                uniform_eta=False):
    """Which alternatives one beam should branch into at this step.

    Two decisions, in order:

    1. *Branch at all?* Only when H(M | C) > ``vne_threshold``
       (:func:`attribute_conditional_vne_step`). Below it the step is emitted as a
       single continuation -- the most probable alternative -- and the beam
       stays as wide as it was, so the search spends its width on the steps
       where the meaning is genuinely unsettled given the attribute.
    2. *Branch into what?* Under ``keep_argmax`` (the default) the most
       probable alternative, always -- so the continuation the model would have
       emitted on its own is never left out of the search -- plus a set
       ``branch_mode`` decides:

       ``'central'`` (the default, the original rule) takes the alternatives
       whose total meaning distance d_j = sum_{i != j} (1 - [K_M]_ji)
       (:func:`meaning_distance_sums`) is at or below ``distance_threshold``,
       most central first. The extra beams go to the meaning consensus.

       ``'diverse'`` takes the top ``max_branch`` alternatives by the
       attribute-conditional dispersion d_j = sum_{i != j} [K_C]_ji (1 - [K_M]_ji)
       (:func:`attribute_dispersion_sums`), most dispersed first: the alternatives
       that share the belief's attribute and mean something else by it. The extra
       beams go to the genuine disagreements about a settled attribute instead --
       which is the same reading of Eq. 10 the gate already branches on, now
       used to pick the branch set as well. Selection here is by rank, not by
       cutoff, which is why ``max_branch`` is the operative control; an
       explicit ``distance_threshold`` acts as a *floor* d_j must clear.

       ``'attr'`` (``ATTR_BRANCH_MODE``, the ``cond_beam_attr`` strategy) is
       ``'diverse'`` with the attribute-normalized risk in place of the
       dispersion: the top ``max_branch`` by :func:`attribute_aware_risks`,
       largest first -- the alternatives whose mean meaning distance to the
       others that share their attribute is largest. An alternative whose risk is
       inf shares no attribute with the others, so it is never ranked. Rank
       selection, the optional floor and ``max_branch`` work as under
       ``'diverse'``.

       ``max_branch`` caps the whole set either way, the argmax included, so it
       stays the number of beams one step can cost.

    The pruning score is untouched by this choice: whichever set is offered, it
    is still ranked by ``sum log p - lambda sum R_j``. The two settings are
    therefore a controlled pair -- same gate, same score, opposite readings of
    which alternatives are worth carrying.

    Turning ``keep_argmax`` off makes the branch set the meaning-central
    alternatives alone, which is a different rule and not just a narrower one:
    the search then need not contain the greedy path at all, since a likely
    token that is a meaning outlier gets no beam and cannot come back. The
    answer can carry less probability mass than greedy's, which is the point if
    what is wanted is the meaning consensus rather than the mode -- but it also
    means the width no longer only *adds* to what the model would have said.
    Either way a shut gate still emits the argmax: there is no branch to choose
    from there, and the step is a plain greedy one.

    ``distance_threshold=None`` (the default) means different things to the two
    constructions, because they select differently. Under ``'central'`` it
    reads the threshold off the step itself, as the mean of its own d_j: keep
    the alternatives that are more meaning-central than average. Under
    ``'diverse'`` it means no cutoff at all -- the top ``max_branch`` by
    dispersion are taken whatever their d_j, since a rank-based rule needs no
    threshold to be well defined. An absolute number is the exact control in
    both (an upper bound under ``'central'``, a lower bound under
    ``'diverse'``), but it is not portable -- d_j is a sum over N - 1 terms, so
    its scale moves with ``top_n``, with ``gamma`` and with the encoder -- and
    there is no value that is right for all three.

    Parameters
    ----------
    ems_meaning_step, ems_attribute_step : (N, d) arrays
        Meaning and attribute embeddings of the step's alternatives.
    probs : (N,) array-like, optional
        Top-N probabilities, re-normalized to eta internally. Uniform if None.
    gamma : float or None, optional
        RBF bandwidth of every meaning kernel here, and of every attribute kernel
        unless ``gamma_attribute`` is set; None selects the cosine kernel.
    gamma_attribute : float, 'cos' or None, optional
        The attribute kernel's own width (:func:`resolve_gamma_attribute`), for the
        gate's H(M | C) and the 'diverse' dispersion. 'central' ranks on K_M
        alone and is unaffected by it. None ties it to ``gamma``.
    vne_threshold : float, optional
        Branch only where H(M | C) exceeds this. Default
        ``DEFAULT_COND_VNE_THRESHOLD``.
    distance_threshold : float or None, optional
        Absolute cutoff on d_j -- an upper bound under ``branch_mode='central'``
        and a lower bound under ``'diverse'``. None uses the step's mean d_j
        under ``'central'`` and applies no cutoff at all under ``'diverse'``.
    max_branch : int or None, optional
        At most this many successors, the argmax first (when kept) and then the
        smallest d_j under ``branch_mode='central'`` / the largest under
        ``'diverse'``. None is unlimited (in practice, N) -- which under
        ``'diverse'`` means the whole alternative set, so the caller is
        expected to pass the beam width here.
    keep_argmax : bool, optional
        Give the most probable alternative a beam whether or not the active
        construction selected it. Default True. Off, the branch set is the
        construction's own choice alone and falls back on its top-ranked
        alternative when the cutoff admits none (on the argmax when nothing
        is ranked at all, which only 'attr' can leave) -- which under
        ``branch_mode='diverse'`` is the sharpest setting of the pair: the
        branch set is then the most attribute-conditionally dispersed alternatives
        and the mode need not be among them at all.
    branch_mode : str, optional
        Which construction builds the branch set: ``'central'`` (default,
        smallest meaning distance), ``'diverse'`` (largest attribute-conditional
        dispersion) or ``'attr'`` (largest attribute-aware risk). See
        ``BRANCH_MODES`` and ``ATTR_BRANCH_MODE``.
    attr_weighted : bool, optional
        ``branch_mode='attr'`` only: eta-weight the attribute-aware risk
        (default) or weight the other alternatives uniformly. See
        :func:`attribute_aware_risks`.
    normalize, norm_mode : optional
        Passed through to the helpers above.
    masks : dict, optional
        This step's token-type masks (:func:`step_kernel_masks`), applied to
        every kernel here -- the gate's and the branch set's. Function-word
        alternatives are then never selected into the branch set and are left
        out of the step-mean cutoff (:func:`selectable`); the argmax slot is
        unaffected. Default None.

    Returns
    -------
    dict with
        'branch_idx'          : list of int, the successor alternatives: the
                                argmax of eta first when ``keep_argmax``, then
                                the alternatives the construction selected, in
                                its own order (most central under 'central',
                                most dispersed under 'diverse'). Never empty,
                                and of length 1 whenever the gate is shut or
                                ``max_branch`` is 1
        'expanded'            : bool, whether the gate opened *and* left more
                                than one successor
        'cond_vne'            : float, H(M | C) at this step
        'vne_joint'/'vne_attribute' : float, its two terms
        'distances'           : (N,) ndarray of d_j -- the quantity the active
                                ``branch_mode`` ranked on, so a meaning
                                distance under 'central', an attribute-gated
                                dispersion under 'diverse' and the
                                attribute-aware risk (inf included) under
                                'attr'
        'distance_threshold'  : float or None, the cutoff actually applied
                                (None when 'diverse' selected by rank alone)
        'branch_mode'         : str, the construction that was used
    """
    if branch_mode not in BRANCH_MODES + (ATTR_BRANCH_MODE,):
        raise ValueError(f'unknown branch_mode {branch_mode!r}; expected one '
                         f'of {BRANCH_MODES + (ATTR_BRANCH_MODE,)}.')

    res = attribute_conditional_vne_step(ems_meaning_step, ems_attribute_step,
                                     probs=probs, gamma=gamma,
                                     normalize=normalize, norm_mode=norm_mode,
                                     masks=masks, gamma_attribute=gamma_attribute,
                                     uniform_eta=uniform_eta)
    if branch_mode == ATTR_BRANCH_MODE:
        # 'diverse' on the attribute-normalized risk: largest first, the threshold
        # an optional floor. An inf risk means no other alternative shares the
        # attribute, so there is no disputed reading to branch into.
        distances = attribute_aware_risks(ems_meaning_step, ems_attribute_step,
                                          probs=probs, gamma=gamma,
                                          normalize=normalize, masks=masks,
                                          gamma_attribute=gamma_attribute,
                                          weighted=attr_weighted,
                                          uniform_eta=uniform_eta)
        eligible = selectable(masks, distances.shape[0]) & np.isfinite(distances)
        order = [int(j) for j in np.argsort(-distances, kind='stable')
                 if eligible[j]]
        cutoff = None if distance_threshold is None else float(distance_threshold)
        selected = [j for j in order if cutoff is None or distances[j] >= cutoff]
    elif branch_mode == 'diverse':
        # Rank by attribute-gated dispersion, largest first: the alternatives that
        # make the belief's attribute and disagree with it about the meaning. The
        # threshold, when one is given at all, is a floor rather than a
        # ceiling -- the selection runs the other way round here, and ``None``
        # therefore means "no cutoff" instead of "the step mean": a rank-based
        # rule is already well defined without one, and ``max_branch`` is what
        # says how many of the top the step can afford.
        distances = attribute_dispersion_sums(ems_meaning_step, ems_attribute_step,
                                          gamma=gamma, normalize=normalize,
                                          masks=masks, gamma_attribute=gamma_attribute)
        eligible = selectable(masks, distances.shape[0])
        order = np.array([int(j) for j in np.argsort(-distances, kind='stable')
                          if eligible[j]])
        cutoff = None if distance_threshold is None else float(distance_threshold)
        selected = [int(j) for j in order
                    if cutoff is None or distances[j] >= cutoff]
    else:
        distances = meaning_distance_sums(ems_meaning_step, gamma=gamma,
                                          normalize=normalize, masks=masks)
        eligible = selectable(masks, distances.shape[0])
        order = np.array([int(j) for j in np.argsort(distances, kind='stable')
                          if eligible[j]])
        # The step mean is taken over the alternatives that can be selected:
        # a masked function-word row carries a constant distance, not a
        # measured one, and would only move the cutoff.
        cutoff = float(np.mean(distances[eligible])) if distance_threshold is None \
            else float(distance_threshold)
        selected = [int(j) for j in order if distances[j] <= cutoff]

    # The real belief: 'keep_argmax' is about the token the model wanted, not
    # about how the dispersion above was weighted.
    eta = _renormalize(probs, distances.shape[0])
    argmax = int(np.argmax(eta))
    if res['cond_vne'] > vne_threshold:
        if keep_argmax:
            # The most probable alternative takes the first slot, whatever the
            # active construction thinks of it. Branching then *adds*
            # hypotheses to the one the model would have emitted anyway instead
            # of replacing it: the greedy continuation is a member of the
            # search, the meaning rule spends only the width left over, and an
            # alternative it promotes has to beat the likely token on sequence
            # score to win.
            keep = [argmax] + [j for j in selected if j != argmax]
        elif selected:
            keep = selected
        else:
            # The construction alone, and nothing cleared the cutoff: an empty
            # branch set would kill the hypothesis outright, so fall back on
            # the alternative the cutoff came closest to keeping -- the most
            # central one under 'central', the most dispersed under 'diverse'
            # and 'attr'. Only 'attr' can leave nothing ranked at all (every
            # risk inf), and then the step emits the mode.
            keep = [int(order[0])] if len(order) else [argmax]
        if max_branch is not None:
            # The argmax is inside the cap, not on top of it, so ``max_branch``
            # stays the number of beams a step can cost -- and under 'diverse'
            # it is also the N of "the top-N most dispersed alternatives".
            keep = keep[:max(1, int(max_branch))]
    else:
        # Nothing to arbitrate: emit the mode, as _generate_stepwise does at a
        # shut entropy gate. keep_argmax governs the branch set, not this.
        keep = [argmax]

    res.update({'branch_idx': keep,
                'expanded': len(keep) > 1,
                'distances': distances,
                'distance_threshold': cutoff,
                'branch_mode': branch_mode})
    return res


# ---------------------------------------------------------------------------
# Semantic pruning for ``sem_beam``
# (``--sem_beam_uncertainty_mode`` / ``--sem_beam_risk_weight``)
#
# ``sem_beam`` is HF's beam search re-implemented, so the branch set is not
# ours to choose: every hypothesis is expanded over the whole vocabulary at
# every step, as the 'beam' baseline is. What is ours is the score the B x V
# candidates are *pruned* on. Left alone that is the cumulative
# log-probability; it carries a weight of its own (w_p), and two semantic terms
# can be added to it, each in either direction. With s_H, s_R in {-1, +1}:
#
#   S(h o y_t) = S(h) + w_p log p(y_t)
#                     + s_H lambda H(M|C)_t(h) + s_R rho R_t(y_t)
#
# The two terms are different kinds of quantity, which is why they are kept
# apart rather than merged into one weight:
#
#   H(M | C)_t(h) is a property of the *hypothesis*. It is measured over the
#   top-N view h stands in front of, before h is extended, so every child of h
#   is charged the same: it separates h from the other live hypotheses, never
#   h's children from each other. It reads "the belief here has settled on an
#   attribute and not on what to say about it".
#     s_H = -1 ('evade')  standing at such a slot costs the hypothesis, so the
#       search prefers continuations that never commit to an unsettled fact --
#       a different phrasing, a fact the model is sure of, or nothing at all.
#       This is the direction every run before the mode existed used.
#     s_H = +1 ('seek')   the mirror image: the search walks *toward* the
#       unsettled slots. It is the control that says how much of 'evade' is
#       the signal and how much is just a penalty on entropy-heavy steps, and
#       it is the setting to use when the point is to surface what the model is
#       unsure about rather than to avoid it.
#
#   R_t(y_t) is a property of the *token*: Eq. 10's risk of the alternative the
#   step emits (:func:`attribute_conditional_risks`), the attribute-normalized one
#   (:func:`attribute_aware_risks`, ``kind='attr'``), or one minus its expected
#   joint-kernel similarity (:func:`joint_risks`, ``kind='joint'``). It does separate a
#   hypothesis's children, so this is the term that decides *which* value to
#   take at a slot, where lambda only decides whether to stand there at all.
#     s_R = -1 ('agree')    the meaning consensus wins -- the sign
#       ``cond_beam_risk_weight`` already uses, and the rule ``mbr`` applies
#       greedily per token, here applied over whole sequences instead.
#     s_R = +1 ('diverse')  the readings that dispute an attribute the rest of the
#       belief shares win.
#
# Not every candidate has an R. The search ranks all B x V continuations while
# R is defined over the top-N view only; the attribute-aware risk is +inf for
# an alternative no other alternative shares an attribute with; and a hypothesis the
# entropy pre-gate skipped was never measured at all. Wherever R is not a
# measurement the neutral value
#
#     R_bar = sum_i eta_i R_i      (over the finite R_i, eta renormalized)
#
# is used instead (:func:`neutral_risk`): the belief's own expected risk, the
# one value that leaves such a candidate neither rewarded nor punished relative
# to the step it came from. Charging 0 there would make "not measured" the
# cheapest thing a hypothesis could do under 'agree' and the most expensive
# under 'diverse' -- a bias rather than a rule. An entropy-gated hypothesis is
# the one case where 0 *is* the measurement: Eq. 10 puts a peaked belief's risk
# at ~0, the mass sitting on the vanishing self-term, and the whole row is
# charged the same amount anyway.
#
# The out-of-view case can be removed outright instead of imputed, by ranking
# only the B x N candidates the risk is actually defined over
# (``SEM_BEAM_ACTION_SPACES``, ``action_space='topn'``). That is the
# sample-restricted action space A of Section 4.2 -- the same restriction every
# other decoder in this module already works under, and the one the risk was
# derived for -- so it is the more honest setting for the risk term and not a
# workaround. What it costs is the property that makes ``sem_beam`` a
# controlled baseline: the search is no longer HF's beam search, since a token
# the model ranks below N can never be taken however well the hypothesis is
# doing, and a hypothesis can only finish at a step whose top-N holds an EOS
# (the length cap still forces one). At N = 20 both are rare, but they are not
# nothing, so the setting belongs to the *run* and not to the weights: switch
# it on for every cell of a comparison or none, or the lambda cells and the rho
# cells are no longer the same search.
#
# Both terms leave the branch set alone, so the four settings are a controlled
# quartet: same search, same candidates, four readings of what a good
# hypothesis is.
#
# w_p (``DEFAULT_SEM_BEAM_LOGP_WEIGHT`` = 1, i.e. off) weighs the likelihood
# against them. It is not a fifth reading but a scale: at w_p = 1 lambda and
# rho are priced in nats, and halving it is the same sweep as doubling both of
# them. w_p = 0 is the one qualitative setting -- the score is then purely
# semantic and the model's own preference among its candidates is gone from the
# ranking. Two configurations cannot work there and are refused rather than
# decoded:
#
#   w_p = 0 with rho = 0        Only the hypothesis-level term is left, and it
#                               is by construction the same for every child of
#                               a hypothesis, so nothing separates one
#                               continuation from another and the search would
#                               rank tokens by id.
#   w_p = 0 in the 'vocab'      Every candidate outside the top-N carries the
#   action space                same imputed R_bar, so V - N of them tie
#                               exactly and are again ordered by id. The
#                               'topn' action space is what makes a purely
#                               semantic score well defined: there every
#                               candidate has a risk of its own.
#
# So "pure MBR beam search" is w_p = 0, rho > 0, action_space = 'topn': beam
# search over the sample-restricted action space with Eq. 10 as the whole
# objective -- what ``--decoding_strategy mbr`` does greedily per token, now
# searched over sequences.
# ---------------------------------------------------------------------------

#: Direction of ``sem_beam``'s H(M | C) term: 'evade' subtracts it -- the
#: hypothesis pays for standing at an unsettled slot, which is what every run
#: before the option did -- and 'seek' adds it.
SEM_BEAM_UNCERTAINTY_MODES = ('evade', 'seek')
DEFAULT_SEM_BEAM_UNCERTAINTY_MODE = 'evade'

#: Direction of ``sem_beam``'s Bayes-risk term: 'agree' subtracts it (prefer the
#: meaning consensus, as ``cond_beam_risk_weight`` does), 'diverse' adds it
#: (prefer the disputed readings of a shared attribute).
SEM_BEAM_RISK_MODES = ('agree', 'diverse')
DEFAULT_SEM_BEAM_RISK_MODE = 'agree'

#: Which risk that term charges: 'cond' is Eq. 10, the attribute-*conditional*
#: risk (:func:`attribute_conditional_risks`); 'attr' the attribute-normalized one
#: (:func:`attribute_aware_risks`), which is what stops an alternative nobody
#: shares an attribute with scoring ~0 for it.
#:
#: The two differ by exactly the attribute mass alternative j was measured against,
#:
#:     R_cond[j] = (sum_{i != j} eta_i [K_C]_ji) * R_attr[j],
#:
#: so 'cond' is "how committed is the belief to disputing j" and 'attr' is "how
#: disputed is j among those who dispute it". That factor is the reason to
#: think about which one a *pruning* score should carry: it is bounded by
#: 1 - eta_j, so R_cond falls as the token's own probability rises. Under
#: ``risk_mode='agree'`` (-rho R) that rewards likely tokens, which is a second
#: helping of the log-probability term the score already has -- and it does not
#: go away at ``logp_weight=0``. 'attr' divides the factor out and is invariant
#: to eta_j, so it is the one that isolates the meaning geometry.
#:
#: Which kind suits which ``risk_mode`` is not symmetric, because the attribute
#: gate only does its job in one direction:
#:
#:   'agree' (minimize R)   needs 'attr'. Under 'cond' an alternative no other
#:                          alternative shares an attribute with has every K_C ~ 0,
#:                          so its risk collapses to ~0 and it *wins* -- the
#:                          same failure the greedy 'mbr' argmin shows, where
#:                          it emits punctuation and off-attribute tail tokens.
#:                          Dividing the gate out leaves such an alternative at
#:                          the imputed R_bar: not rewarded.
#:   'diverse' (maximize R) needs 'cond'. Keeping the gate multiplicative is
#:                          what suppresses those same off-attribute alternatives
#:                          when the score is looking for the largest R (see
#:                          :func:`attribute_dispersion_sums`, which ranks on this
#:                          quantity for exactly that reason). 'attr' is a mean,
#:                          so it cannot tell "disputed by one straggler" from
#:                          "disputed by a third of the belief" -- the attribute
#:                          mass it divides out is precisely what made the
#:                          dispute broad -- and it leaves an off-attribute
#:                          alternative at R_bar, which under a maximum is a
#:                          top score rather than a neutral one.
#:
#: So the gate belongs in the numerator when maximizing and divided out when
#: minimizing. The eta_j factor cuts the other way in each case too: 'cond'
#: rewards likely tokens under 'agree' and unlikely ones under 'diverse', while
#: 'attr' is neutral to it in both -- which is the reason to pick 'attr' under
#: 'diverse' anyway, at the cost of the flatness above.
#:
#: All of the above reads 'attr' with the self-term left out, as ``mbr_attr``
#: has it. ``sem_beam`` keeps it in by default (``DEFAULT_SEM_BEAM_ATTR_SELF``),
#: and that moves 'attr' part of the way back towards 'cond'. With
#: c_j = sum_{i != j} eta_i [K_C]_ji the attribute mass from the others,
#:
#:     R_attr_self[j] = R_cond[j] / (eta_j + c_j) = R_attr[j] * c_j / (eta_j + c_j):
#:
#: where the others carry j's attribute (c_j >> eta_j) it is the old 'attr', and
#: where they do not (c_j << eta_j) it falls to R_cond[j] / eta_j ~ 0. So an
#: off-attribute alternative is ~0 again -- rewarded under 'agree', suppressed under
#: 'diverse', which is the gate working in the maximizing direction -- and eta_j
#: is back in the risk, lowering it for a likely token as 'cond' does. Under
#: uniform weights (``--no-mbr_attr_weighted`` / ``--uniform_eta``) the
#: self-term's weight is the same for every j, so eta_j stays out while the
#: off-attribute reading still goes to ~0.
#:
#: 'joint' (:func:`joint_risks`) is plain MBR with the product kernel
#: K_M * K_C -- the one H(M | C)'s joint entropy is taken over -- as the
#: utility, R_joint[j] = 1 - sum_i eta_i [K_M]_ji [K_C]_ji, i = j included.
#: Since 1 - K_M K_C = (1 - K_C) + K_C (1 - K_M), with m_j = eta_j + c_j the
#: attribute mass j is measured against (itself included),
#:
#:     R_joint[j] = R_cond[j] + (1 - m_j):
#:
#: Eq. 10 plus the share of the belief that does not make j's attribute at all.
#: Where every alternative makes the same attribute (m_j = 1) it is Eq. 10, as
#: 'attr' with its self-term is; where j leaves the attribute the others make it
#: goes to ~1 - eta_j instead of ~0. So an off-attribute alternative is charged
#: rather than rewarded under 'agree' -- without dividing eta_j out, and with
#: no +inf to impute -- and under 'diverse' that same term makes it a top
#: score, so 'diverse' still wants 'cond'. Like the other two it is bounded by
#: 1 - eta_j (the self-term contributes eta_j to the similarity), so a likely
#: token is discounted as it is under 'cond'.
SEM_BEAM_RISK_KINDS = ('cond', 'attr', 'joint')
DEFAULT_SEM_BEAM_RISK_KIND = 'cond'

#: Whether ``sem_beam``'s 'attr' risk keeps alternative j itself in both of its
#: sums (``attribute_aware_risks(include_self=True)``). On by default; False is
#: the ``mbr_attr`` risk every sem_beam 'attr' run before this option used.
DEFAULT_SEM_BEAM_ATTR_SELF = True

#: What ``sem_beam`` ranks at each step. 'vocab' is HF's beam search: every
#: hypothesis is expanded over the whole vocabulary, which is what makes the
#: unguided run token-identical to the 'beam' baseline. 'topn' restricts each
#: hypothesis to its own top-N alternatives -- the sample-restricted action
#: space A of Section 4.2, the one the risk is defined over -- so every
#: candidate the search ranks has a measured R_i and none has to be imputed.
#: See :func:`sem_beam_risks`' section header for what that buys and costs.
SEM_BEAM_ACTION_SPACES = ('vocab', 'topn')
DEFAULT_SEM_BEAM_ACTION_SPACE = 'vocab'

#: Weight w_p on the log-probability term of ``sem_beam``'s pruning score. 1.0
#: leaves it as it is -- log p in nats, which is what lambda and rho are priced
#: against -- and 0.0 drops it, leaving a purely semantic score. See the
#: section header above for the two settings that are refused at w_p = 0.
DEFAULT_SEM_BEAM_LOGP_WEIGHT = 1.0


def sem_beam_signs(uncertainty_mode=DEFAULT_SEM_BEAM_UNCERTAINTY_MODE,
                   risk_mode=DEFAULT_SEM_BEAM_RISK_MODE):
    """(s_H, s_R): the signs the two semantic terms enter the pruning score with.

    See the section header above for what each direction means.

    Raises
    ------
    ValueError
        For a mode outside ``SEM_BEAM_UNCERTAINTY_MODES`` /
        ``SEM_BEAM_RISK_MODES``.
    """
    if uncertainty_mode not in SEM_BEAM_UNCERTAINTY_MODES:
        raise ValueError(f'sem_beam uncertainty mode must be one of '
                         f'{SEM_BEAM_UNCERTAINTY_MODES}, got {uncertainty_mode!r}')
    if risk_mode not in SEM_BEAM_RISK_MODES:
        raise ValueError(f'sem_beam risk mode must be one of '
                         f'{SEM_BEAM_RISK_MODES}, got {risk_mode!r}')
    return (-1.0 if uncertainty_mode == 'evade' else 1.0,
            -1.0 if risk_mode == 'agree' else 1.0)


def neutral_risk(risks, probs=None, uniform_eta=False):
    """The belief's own expected risk R_bar = sum_i eta_i R_i.

    What a candidate with no risk of its own is charged -- one outside the
    step's top-N view, or an 'attr' alternative whose risk is +inf. Only the
    finite entries enter, with eta renormalized over them; a step whose risks
    are all +inf has no measurement to average and gets 0.0.

    Parameters
    ----------
    risks : (N,) array-like
        The step's per-alternative risks, +inf allowed.
    probs : (N,) array-like, optional
        Top-N probabilities, re-normalized to eta. Uniform if None.

    Returns
    -------
    float
    """
    risks = np.asarray(risks, dtype=np.float64).ravel()
    finite = np.isfinite(risks)
    if not finite.any():
        return 0.0
    w = _renormalize(_measure_probs(probs, uniform_eta), risks.shape[0])[finite]
    total = w.sum()
    w = w / total if total > 0 else np.full(w.shape[0], 1.0 / w.shape[0])
    return float(w @ risks[finite])


def joint_risks(ems_meaning_step, ems_attribute_step, probs=None,
                gamma=DEFAULT_GAMMA, normalize=True, masks=None,
                gamma_attribute=None, uniform_eta=False):
    """The Bayes risk of every alternative under the joint kernel's loss.

        R_j = 1 - sum_i eta_i [K_M]_ji [K_C]_ji

    MBR with the product kernel K_M * K_C as the utility, i = j included:
    one minus the belief mass that makes j's attribute *and* says what j says
    about it. Eq. 10 plus the mass that does not make j's attribute at all -- see
    the 'joint' entry of ``SEM_BEAM_RISK_KINDS``.

    Parameters
    ----------
    See :func:`attribute_conditional_risks`.

    Returns
    -------
    (N,) ndarray
        R_j, in [0, 1 - eta_j] under the RBF kernel and the masks, in [0, 2]
        under the cosine fallback.
    """
    attribute_gamma = resolve_gamma_attribute(gamma, gamma_attribute)
    M, C = _paired_rows(ems_meaning_step, ems_attribute_step, normalize)
    eta = _renormalize(_measure_probs(probs, uniform_eta), M.shape[0])
    K_M = _gram(M, gamma, 'meaning', masks)
    K_C = _gram(C, attribute_gamma, 'attribute', masks)
    return 1.0 - (K_M * K_C) @ eta


def sem_beam_risks(ems_meaning_step, ems_attribute_step, probs=None,
                   gamma=DEFAULT_GAMMA, normalize=True, masks=None,
                   gamma_attribute=None, kind=DEFAULT_SEM_BEAM_RISK_KIND,
                   attr_weighted=True, uniform_eta=False,
                   attr_self=DEFAULT_SEM_BEAM_ATTR_SELF):
    """One step's per-alternative risk R_i for ``sem_beam``'s pruning score.

    Eq. 10's risk under ``kind='cond'`` (:func:`attribute_conditional_risks`),
    the attribute-normalized one under ``kind='attr'``
    (:func:`attribute_aware_risks`), or one minus the expected joint-kernel
    similarity under ``kind='joint'`` (:func:`joint_risks`). The returned
    risks are finite throughout:
    an 'attr' +inf -- alternative j shares its attribute with nobody, so there is
    no disputed reading to reward or punish -- is replaced by the neutral value
    the caller charges an out-of-view candidate, so the two "not a measurement"
    cases are handled by one rule. ``raw`` keeps the +inf for the records.
    Under ``attr_self`` that case is all but gone: j's own weight keeps the
    denominator positive and such an alternative gets R ~ 0 instead.

    Note this is *not* filtered by :func:`selectable`. The function-word
    exclusion is a rule about what an MBR argmin may *emit*; here R only moves a
    score the search already built, the search is free to take a function word
    on likelihood as HF's beam does, and a masked function-word row carries the
    mode's constant rather than a measurement -- which the neutral value cannot
    repair, since the constant is finite. Under ``function_mode='low'`` that
    constant is ~0, so under 'cond' and 'attr' with its self-term a function
    word looks maximally agreeing, and under 'joint' -- where ~0 similarity to
    everyone is ~all of the loss -- it is charged ~1 - eta_j, maximally
    disagreeing; pair the risk term with ``--kernel_masks equidistant`` if that
    matters, or leave the masks off.

    Parameters
    ----------
    ems_meaning_step, ems_attribute_step : (N, d) arrays
        Meaning and attribute embeddings of the step's N alternatives.
    probs : (N,) array-like, optional
        Top-N probabilities, re-normalized to eta. Uniform if None.
    gamma, normalize, masks, gamma_attribute : optional
        As everywhere else in this module.
    kind : str, optional
        One of ``SEM_BEAM_RISK_KINDS``. Default ``DEFAULT_SEM_BEAM_RISK_KIND``.
    attr_weighted : bool, optional
        ``kind='attr'`` only: eta-weight the other alternatives (default) or
        weight them uniformly. See :func:`attribute_aware_risks`.
    attr_self : bool, optional
        ``kind='attr'`` only: keep alternative j in both sums of its own risk
        (default ``DEFAULT_SEM_BEAM_ATTR_SELF``), or leave it out as
        ``mbr_attr`` does. See :func:`attribute_aware_risks`.

    Returns
    -------
    dict with
        'risks'   : (N,) ndarray, finite throughout
        'raw'     : (N,) ndarray, before the +inf replacement
        'neutral' : float, R_bar -- what a candidate outside the top-N view,
                    or an alternative whose raw risk was +inf, is charged
    """
    if kind not in SEM_BEAM_RISK_KINDS:
        raise ValueError(f'sem_beam risk kind must be one of '
                         f'{SEM_BEAM_RISK_KINDS}, got {kind!r}')
    if kind == 'attr':
        raw = attribute_aware_risks(ems_meaning_step, ems_attribute_step,
                                    probs=probs, gamma=gamma,
                                    normalize=normalize, masks=masks,
                                    gamma_attribute=gamma_attribute,
                                    weighted=attr_weighted,
                                    uniform_eta=uniform_eta,
                                    include_self=attr_self)
    elif kind == 'joint':
        raw = joint_risks(ems_meaning_step, ems_attribute_step, probs=probs,
                          gamma=gamma, normalize=normalize, masks=masks,
                          gamma_attribute=gamma_attribute, uniform_eta=uniform_eta)
    else:
        raw = attribute_conditional_risks(ems_meaning_step, ems_attribute_step,
                                      probs=probs, gamma=gamma,
                                      normalize=normalize, masks=masks,
                                      gamma_attribute=gamma_attribute,
                                      uniform_eta=uniform_eta)
    neutral = neutral_risk(raw, probs, uniform_eta=uniform_eta)
    return {'risks': np.where(np.isfinite(raw), raw, neutral),
            'raw': raw, 'neutral': neutral}


# ---------------------------------------------------------------------------
# DoLa: Decoding by Contrasting Layers (--decoding_strategy dola)
# ---------------------------------------------------------------------------
# Chuang et al., ICLR 2024 (https://huggingface.co/papers/2309.03883). A
# factuality baseline that needs no second model and no retrieval: at every
# step the emitted distribution is the final layer's log-softmax minus that of
# an earlier ("premature") layer, picked per step as the candidate layer whose
# distribution the final one departs from most in Jensen-Shannon divergence.
# The reading is that what the upper blocks add over the lower ones is the
# factual recall, so subtracting the earlier layer keeps it and cancels the
# surface preference both layers already share.
#
# Nothing here re-implements it. transformers dropped DoLa from the library in
# v5 and the reference implementation now lives in a `custom_generate` repo on
# the Hub, which ``model.generate(custom_generate=..., trust_remote_code=True)``
# fetches and runs -- that is the official code, run as published, and it is
# what ``DecodingLLM._generate_hf`` hands the 'dola' strategy to. This module only
# holds the settings and validates them before a run starts, the way the other
# strategies' defaults live here.
#
# The repo id below can equally be a local directory laid out the same way
# (a `custom_generate/generate.py` inside it), which is how a node with no
# outbound network runs this baseline: clone the repo once, point
# --dola_custom_generate at the clone. Either way it is remote code, so
# ``generate`` is called with trust_remote_code=True.
DOLA_CUSTOM_GENERATE = 'transformers-community/dola'

#: Which earlier layers the final one is contrasted against. 'low' is the lower
#: half of the blocks (the first 20 for a model deeper than 40), 'high' the
#: upper half (the last 20), and an explicit list names them outright -- layer
#: 0 is the embedding, and the reference code starts its search at layer 2 when
#: the embeddings are tied, since an early exit from a tied embedding is the
#: identity. Both the paper and the HF repo put 'low' on long-answer generation
#: and 'high' on short-answer QA; the datasets these baselines decode
#: (factscore_bio, longfact) are the long-answer case, hence this default.
#: On a short-answer run (trivia_qa) pass --dola_layers high.
DOLA_LAYER_MODES = ('low', 'high')
DEFAULT_DOLA_LAYERS = 'low'

#: DoLa's own repetition penalty. The contrast sharpens the distribution onto
#: whatever the upper layers favour and loops without a penalty, so the paper
#: uses one and the reference implementation warns below 1.2. It is part of the
#: method rather than a knob shared with the other baselines -- which means
#: 'dola' at this default differs from 'greedy' in two ways at once. Pass
#: --dola_repetition_penalty 1.0 for the layer contrast on its own.
DEFAULT_DOLA_REPETITION_PENALTY = 1.2


def resolve_dola_layers(layers=DEFAULT_DOLA_LAYERS):
    """What ``generate`` should get as ``dola_layers``, validated first.

    Accepts 'low' / 'high', a sequence of layer indices, or a comma-separated
    string of them ('18,20', as a command line spells a list), and returns the
    string or a list of ints. Checked here so a typo fails where the run is
    configured: the Hub implementation reaches its own check only once the
    model has loaded and the first prompt is being decoded, and ``None`` gets
    there as a bare ``assert``.

    Parameters
    ----------
    layers : str or sequence of int

    Returns
    -------
    str or list of int

    Raises
    ------
    ValueError
        For None, an empty selection, a negative index, or any other string.
    """
    if layers is None:
        raise ValueError("dola_layers must be set for --decoding_strategy "
                         f"dola: one of {DOLA_LAYER_MODES}, or layer indices "
                         "like '18,20'.")
    if isinstance(layers, str):
        text = layers.strip()
        if text.lower() in DOLA_LAYER_MODES:
            return text.lower()
        parts = [p for p in text.replace(' ', ',').split(',') if p]
        try:
            indices = [int(p) for p in parts]
        except ValueError:
            raise ValueError(f'Unknown dola_layers {layers!r}; expected one of '
                             f"{DOLA_LAYER_MODES} or layer indices like "
                             "'18,20'.") from None
    else:
        try:
            indices = [int(i) for i in layers]
        except TypeError:
            raise ValueError(f'Unknown dola_layers {layers!r}; expected one of '
                             f'{DOLA_LAYER_MODES} or a sequence of layer '
                             'indices.') from None
    if not indices:
        raise ValueError('dola_layers named no layer to contrast against.')
    if any(i < 0 for i in indices):
        # The reference implementation keeps the indices below the final layer
        # and silently drops the rest, so a negative one would not be reported
        # either -- it would just make the candidate set smaller than asked.
        raise ValueError(f'dola_layers must be non-negative layer indices, '
                         f'got {indices}.')
    return indices


# ---------------------------------------------------------------------------
# Contrastive search (--decoding_strategy contrastive)
# ---------------------------------------------------------------------------
# Su et al., NeurIPS 2022 (https://huggingface.co/papers/2202.06417). A
# degeneration fix rather than a factuality method, and the natural companion
# to the greedy baseline: each step takes the model's top-k tokens and picks
# the one maximizing
#
#     (1 - alpha) p(y | y_<t) - alpha * max_{j < t} cos(h_y, h_j),
#
# i.e. likelihood traded off against how similar the candidate's hidden state
# is to the tokens already emitted. The penalty is what stops the repetition
# loops greedy decoding falls into on long answers, without the randomness
# sampling buys it with.
#
# As for DoLa, nothing here re-implements it: transformers 5 moved contrastive
# search out of the library into a `custom_generate` repo, and the library's
# own deprecation warning asks for exactly the call this module configures.
# Note that on this version the two knobs alone are NOT enough -- `generate`
# routes `penalty_alpha` to the moved implementation and then refuses it with
# "Contrastive Search requires `trust_remote_code=True`", so the repo has to be
# named and trusted explicitly. A local directory with the same
# `custom_generate/generate.py` layout works in its place, for an offline node.
CONTRASTIVE_CUSTOM_GENERATE = 'transformers-community/contrastive-search'

#: alpha above: how much of the score is the degeneration penalty rather than
#: the likelihood. 0.6 with k = 4 is the pairing the paper reports and the HF
#: docs use. At alpha = 0 the penalty is gone and the rule is plain top-k
#: argmax, i.e. greedy -- which is why it is refused rather than silently run.
DEFAULT_CONTRASTIVE_PENALTY_ALPHA = 0.6

#: k above: how many of the model's most probable tokens the penalty ranks.
#: Larger k lets the penalty reach further down the distribution, at a forward
#: pass per candidate per step. k = 1 leaves nothing to rank, so it is refused
#: for the same reason alpha = 0 is.
DEFAULT_CONTRASTIVE_TOP_K = 4

#: Expand the k candidates one at a time instead of as one batch of k
#: (``low_memory`` in ``generate``). The rule has to run a forward pass per
#: candidate per step to read its hidden state; batched, that is a batch of k
#: over the whole KV cache, which is what makes contrastive search the
#: memory-hungriest baseline here -- roughly k times greedy's activation
#: footprint, on top of a cache k times replicated. Sequential trades that for
#: k smaller passes and a cache cropped back after each one. The arithmetic is
#: identical either way, so this changes only what a run costs and never what
#: it answers; False (batched) is the faster default, and True is the setting
#: for a long-answer run on a model large enough to fill the card on its own.
DEFAULT_CONTRASTIVE_LOW_MEMORY = False

#: The KV cache ``generate`` builds for the run. The rule looks one token ahead
#: and then rolls the cache back (``crop(-1)``) -- once per step under
#: ``low_memory``, and once at the end to hand back a cache consistent with the
#: other decoding methods. A sliding-window layer cannot be rolled back: past
#: the window the states the crop would restore have already been dropped, so
#: on a sliding-window model (gemma) the crop raises mid-run and the run dies
#: after decoding, with the answer already generated. 'dynamic_full' keeps
#: every layer's full past instead. The repo forces it itself, but only on
#: transformers <= 5.14.1; above that it leaves the choice to the caller and
#: the default cache follows the model config, hence sliding layers and the
#: crash. It is a memory setting and not a decoding one: the sliding window
#: lives in the attention mask, not in the cache, so a fuller cache is only a
#: longer past kept around and never a different answer.
#:
#: 'dynamic_full' itself is gone after 5.14.1 -- ``generate`` rejects it as an
#: invalid ``cache_implementation`` -- so :func:`contrastive_cache_kwargs`
#: names it only up to that version and hands newer ones the same cache built
#: by hand.
CONTRASTIVE_CACHE_IMPLEMENTATION = 'dynamic_full'

#: The last transformers release that knows 'dynamic_full', and the version
#: the repo gates its own default on. The two sides have to agree: at or
#: below it the repo passes 'dynamic_full' on its own, and a cache object
#: passed alongside raises "Passing both `cache_implementation` ... and
#: `past_key_values` ... is unsupported".
CONTRASTIVE_DYNAMIC_FULL_MAX_VERSION = '5.14.1'


def contrastive_cache_kwargs(model_config, transformers_version=None):
    """The ``generate`` kwargs that give contrastive search a croppable cache.

    Up to ``CONTRASTIVE_DYNAMIC_FULL_MAX_VERSION`` that is
    ``cache_implementation='dynamic_full'``. Later versions dropped the
    option, so the cache it described is built here instead: the
    config's own ``DynamicCache`` with every sliding-window layer swapped for
    a full one, the same swap the library made for 'dynamic_full'. It is
    passed as ``past_key_values``, which makes it one run's cache: build it
    anew for every ``generate`` call.

    Newer versions can also roll a sliding layer back by recording its past
    (``activate_past_recording``), but only if something crops it back to the
    window after every step, and the repo's batched loop does not.

    Parameters
    ----------
    model_config : transformers.PretrainedConfig
        The generating model's config. Only read above the version cut, and
        a multimodal config is fine: the cache reads its text config.
    transformers_version : str, optional
        The version to decide for; defaults to the installed one.

    Returns
    -------
    dict
    """
    from packaging import version
    import transformers
    from transformers import cache_utils

    installed = (transformers.__version__ if transformers_version is None
                 else transformers_version)
    if (version.parse(installed)
            <= version.parse(CONTRASTIVE_DYNAMIC_FULL_MAX_VERSION)):
        return {'cache_implementation': CONTRASTIVE_CACHE_IMPLEMENTATION}

    to_full = {cache_utils.DynamicSlidingWindowLayer:
               lambda layer: cache_utils.DynamicLayer()}
    hybrid = getattr(cache_utils,
                     'LinearAttentionAndSlidingWindowAttentionLayer', None)
    if hybrid is not None:
        to_full[hybrid] = lambda layer: (
            cache_utils.LinearAttentionAndFullAttentionLayer(
                number_of_states=layer.number_of_states))
    cache = cache_utils.DynamicCache(config=model_config)
    cache.layers = [to_full[type(layer)](layer) if type(layer) in to_full
                    else layer for layer in cache.layers]
    return {'past_key_values': cache}


def resolve_contrastive_search(penalty_alpha=DEFAULT_CONTRASTIVE_PENALTY_ALPHA,
                               top_k=DEFAULT_CONTRASTIVE_TOP_K):
    """(penalty_alpha, top_k) for contrastive search, validated first.

    Both conditions are the ones ``generate`` routes on: with
    ``penalty_alpha > 0`` and ``top_k > 1`` it runs contrastive search, and
    with either one outside that it quietly runs *greedy search* instead. That
    silence is the reason for this function -- a run configured with alpha = 0
    would finish, write its file and look like a contrastive-search baseline
    while being a second copy of the greedy one.

    Parameters
    ----------
    penalty_alpha : float
    top_k : int

    Returns
    -------
    (float, int)

    Raises
    ------
    ValueError
        For a non-positive alpha, a top_k below 2, or a non-numeric value.
    """
    try:
        alpha = float(penalty_alpha)
    except (TypeError, ValueError):
        raise ValueError('contrastive search needs a numeric penalty_alpha, '
                         f'got {penalty_alpha!r}.') from None
    try:
        k = int(top_k)
    except (TypeError, ValueError):
        raise ValueError('contrastive search needs an integer top_k, got '
                         f'{top_k!r}.') from None
    if not alpha > 0:
        raise ValueError(f'contrastive search needs penalty_alpha > 0, got '
                         f'{alpha}: at 0 the degeneration penalty is gone and '
                         'generate() silently runs greedy search instead.')
    if k <= 1:
        raise ValueError(f'contrastive search needs top_k > 1, got {k}: with a '
                         'single candidate there is nothing for the penalty to '
                         'rank and generate() silently runs greedy search '
                         'instead.')
    return alpha, k
