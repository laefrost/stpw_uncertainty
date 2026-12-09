"""Compact per-step logit records.

``LLM.generate_with_topk`` used to store the model's full ``(vocab,)`` logit vector
with every generation step. At a 150k-token vocabulary that is ~600 KB per step --
the dominant term in a generations file by two orders of magnitude, and almost
entirely waste: the pipeline only ever reads the top few alternatives of a step plus
the probability of the token that was actually emitted.

A compact record keeps

* ``top_ids`` / ``top_logits`` -- the ``K`` highest-scoring tokens in descending
  order, the raw logits exactly as ``torch.topk`` returns them (``K`` =
  :data:`DEFAULT_TOP_K`);
* ``logZ``         -- ``logsumexp`` over the *whole* vocabulary;
* ``chosen_logit`` -- the raw logit of the token the step emitted, which need not be
  among the top ``K``;
* ``vocab_size``   -- width of the distribution the record was reduced from.

``logZ`` is what makes this lossless where it matters rather than merely small:
``log p(v) = logit_v - logZ`` is the exact full-vocabulary log-probability of any
token whose logit is kept, so the out-of-top-K fallback in
:func:`~utils.subsequences.build_step_alternatives` stays exact instead of becoming
an approximation of itself.

What a compact record cannot answer is anything that reads the *whole* vocabulary,
such as multinomial sampling over the full distribution (``method='sampling'``); that
raises rather than quietly degrading.

:class:`StepLogits` is the single reader of both formats: a full ``(vocab,)`` logit
vector (older generation files, or logits handed over as they are produced) and the
compact record, both through the same code path.
"""

import torch

#: Alternatives kept per step by ``generate_with_topk``. Comfortably above every
#: ``--n`` the pipeline is run with and above the nucleus branch's ``max_k=20``
#: cap, because a generation run is expensive to repeat and the marginal cost of
#: headroom is 8 bytes per step per alternative.
DEFAULT_TOP_K = 100


def is_compact(step):
    """Does this step record carry a compact logit record rather than full logits?"""
    return isinstance(step, dict) and 'top_logits' in step


def compact_logits(logits, chosen_id=None, top_k=DEFAULT_TOP_K):
    logits = torch.as_tensor(logits).detach().float().reshape(-1)   # stays on device
    k = max(1, min(int(top_k), int(logits.numel())))
    top_logits, top_ids = torch.topk(logits, k)
    logZ = torch.logsumexp(logits, dim=-1)
    chosen = logits[int(chosen_id)] if chosen_id is not None else None
    record = {'top_ids': top_ids.to(torch.int32).cpu(),
              'top_logits': top_logits.cpu(),
              'logZ': float(logZ),
              'vocab_size': int(logits.numel())}
    if chosen is not None:
        record['chosen_logit'] = float(chosen)
    return record


class StepLogits:
    """One step's distribution, whichever way it was stored.

    Built from a full logit vector (:meth:`from_full`, the online decoder) or from a
    compact record (:meth:`from_record`, a generations file), and exposing only what
    the alternative-building code actually needs: the top-``k`` prefix, and the
    full-vocabulary log-probability of a named token.
    """

    __slots__ = ('_full', 'ids', 'logits', 'logZ', 'vocab_size', '_extra')

    def __init__(self, full=None, ids=None, logits=None, logZ=None,
                 vocab_size=None, extra=None):
        self._full = full
        self.ids = ids
        self.logits = logits
        self.logZ = logZ
        self.vocab_size = vocab_size
        # token id -> raw logit for tokens outside the stored prefix; carries the
        # emitted token, whose probability the caller needs even when the step put
        # it below rank K.
        self._extra = {} if extra is None else extra

    # -- constructors -------------------------------------------------------

    @classmethod
    def from_full(cls, logits):
        """Wrap a full ``(vocab,)`` logit vector; nothing is sorted until asked for."""
        full = torch.as_tensor(logits).detach().float().reshape(-1)
        return cls(full=full, logZ=float(torch.logsumexp(full.double(), dim=-1)),
                   vocab_size=int(full.numel()))

    @classmethod
    def from_record(cls, record):
        """Wrap a compact record as written by :func:`compact_logits`."""
        ids = torch.as_tensor(record['top_ids']).reshape(-1).long()
        logits = torch.as_tensor(record['top_logits']).reshape(-1).float()
        extra = {}
        chosen_logit = record.get('chosen_logit')
        chosen_id = record.get('chosen_id')
        if chosen_logit is not None and chosen_id is not None:
            extra[int(chosen_id)] = float(chosen_logit)
        return cls(ids=ids, logits=logits, logZ=float(record['logZ']),
                   vocab_size=int(record.get('vocab_size', int(ids.max()) + 1)),
                   extra=extra)

    @classmethod
    def from_step(cls, step, chosen_id=None):
        """Read whichever format a step record (or a bare tensor) holds.

        ``chosen_id`` supplies the emitted token when the record stores its logit but
        not its id -- which is how ``generate_with_topk`` writes it, the id already
        being in ``gen_ids``.
        """
        if torch.is_tensor(step) or not isinstance(step, dict):
            return cls.from_full(step)
        if is_compact(step):
            if chosen_id is not None and 'chosen_id' not in step:
                step = dict(step, chosen_id=chosen_id)
            return cls.from_record(step)
        if 'logits' in step:
            return cls.from_full(step['logits'])
        raise KeyError("step record has neither 'top_logits' (compact) nor 'logits' "
                       "(full); cannot read its distribution.")

    # -- queries ------------------------------------------------------------

    @property
    def n_stored(self):
        """How many alternatives can be served -- the vocabulary, or the stored ``K``."""
        return self.vocab_size if self._full is not None else int(self.ids.numel())

    @property
    def is_full(self):
        return self._full is not None

    def full_logits(self):
        """The whole ``(vocab,)`` vector, or ``None`` when only a prefix was stored."""
        return self._full

    def top(self, k):
        """The ``k`` highest-scoring tokens, descending: ``(ids, logits)``.

        Identical to ``torch.topk`` on the full vector; on a compact record it is the
        stored prefix, which is the same thing as long as ``k <= K``.
        """
        k = int(k)
        if k > self.n_stored:
            raise ValueError(
                f'step stores only {self.n_stored} alternatives but {k} were requested. '
                f'Lower the --n of this run, or regenerate with a larger '
                f'--store_top_k (see utils.step_logits.DEFAULT_TOP_K).')
        if self._full is not None:
            logits, ids = torch.topk(self._full, k)
            return ids, logits
        return self.ids[:k], self.logits[:k]

    def log_prob(self, token_id):
        """``log p(token_id)`` under the full vocabulary, or ``None`` if not recoverable.

        Exact in every case it answers: a stored logit minus ``logZ`` is the same
        number a softmax over the whole vocabulary would produce.
        """
        if token_id is None:
            return None
        token_id = int(token_id)
        if self._full is not None:
            if not 0 <= token_id < self._full.numel():
                return None
            return float(self._full[token_id]) - self.logZ
        if token_id in self._extra:
            return self._extra[token_id] - self.logZ
        hit = (self.ids == token_id).nonzero()
        if hit.numel():
            return float(self.logits[int(hit[0])]) - self.logZ
        return None

    def prob(self, token_id):
        """``p(token_id)`` under the full vocabulary, or ``None`` if not recoverable."""
        lp = self.log_prob(token_id)
        return None if lp is None else float(torch.exp(torch.tensor(lp, dtype=torch.float64)))

    def top_p_prefix(self, p, temperature=1.0, max_k=None):
        """The nucleus at mass ``p``: ``(ids, logits)`` of the tokens it keeps.

        Mirrors :func:`utils.subsequences.top_p_scaling`'s rule -- the highest-ranked
        token is always kept, and the token carrying the cumulative mass past ``p`` is
        kept with it. ``max_k`` caps the result, and the cap is what lets a compact
        record answer at all: the nucleus is a prefix of the sorted vocabulary, so a
        stored prefix covers it whenever the cap is inside ``K``.

        The masses compared against ``p`` are always full-vocabulary probabilities
        (``exp(logit - logZ)``), never a prefix renormalisation -- renormalising would
        inflate them and close the nucleus early. The comparison runs in float64, so
        a token sitting exactly on the ``p`` boundary can fall on the other side of it
        than a float32 cumsum would have put it.
        """
        limit = self.n_stored if max_k is None else max(1, min(int(max_k), self.n_stored))
        ids, logits = self.top(limit)

        if temperature in (None, 1.0):
            scaled, logZ = logits, self.logZ
        elif self._full is not None:
            scaled = logits / temperature
            logZ = float(torch.logsumexp((self._full / temperature).double(), dim=-1))
        else:
            raise ValueError(
                'a compact step record cannot be re-scaled by temperature: the '
                'full-vocabulary normaliser of the scaled distribution is not '
                'recoverable from a stored prefix.')

        cumulative = torch.cumsum(torch.exp(scaled.double() - logZ), dim=-1)
        reached = bool((cumulative >= p).any())
        if reached:
            keep = int((cumulative >= p).float().argmax()) + 1
        elif max_k is not None or self._full is not None:
            # Either the cap closed the nucleus before p did (the cap wins, as the
            # reference's max_k does), or p is unreachable on a full distribution.
            keep = limit
        else:
            raise ValueError(
                f'the {limit} stored alternatives of this step hold only '
                f'{float(cumulative[-1]):.4f} of the probability mass, below the '
                f'requested top-p {p}; regenerate with a larger --store_top_k to '
                f'select on this step.')
        keep = max(1, min(keep, limit))
        return ids[:keep], logits[:keep]
