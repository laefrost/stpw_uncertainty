"""The NLI model behind semantic entropy: entailment / neutral / contradiction per pair."""
import torch
from contextlib import contextmanager
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification


@contextmanager
def _maybe_track(timer, stage, items):
    """Track a block on ``timer`` when one was supplied, otherwise do nothing."""
    if timer is None:
        yield
        return
    with timer.track(stage, items=items):
        yield


class NLI():
    """
    Wrapper around a Natural Language Inference (NLI) model for classifying
    textual entailment relationships between sentence pairs.

    Uses a HuggingFace pipeline internally to classify pairs as
    entailment (2), neutral (1), or contradiction (0).
    """
    def __init__(self, model_id='microsoft/deberta-v3-base-mnli', device=None, fp16=False,
                 batch_size=64, max_length=None, timer=None):
        self.model_id = model_id
        # Optional utils.timing.StageTimer; splits tokenization from GPU forward time.
        self.timer = timer
        # Prefix for the timing stage names, set via stage_scope().
        self.stage_prefix = ''
        # Active (premise, hypothesis) -> distribution cache, or None. Set by
        # pair_cache(); see there for why the consumers overlap at all.
        self._pair_cache = None
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.tokenizer.truncation_side = "left"

        if device is None:
            if torch.cuda.is_available():
                device = 'cuda'
            elif getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'
        self.device = torch.device(device)
        self.model.to(self.device)
        if fp16 and self.device.type == 'cuda':
            self.model.half()

        self.batch_size = batch_size
        model_max = getattr(self.tokenizer, 'model_max_length', 512)
        if max_length is None:
            max_length = 512 if model_max is None or model_max > 100000 else model_max
        self.max_length = max_length

        # Label order differs between checkpoints (e.g. MoritzLaurer/DeBERTa-v3-base-mnli
        # is entailment/neutral/contradiction), so map through the model's own
        # id2label rather than assuming positions.
        self.label_values = {}
        self.contradiction_index = None
        for idx, name in self.model.config.id2label.items():
            name = str(name).lower()
            self.label_values[int(idx)] = 2 if name == 'entailment' else (0 if name == 'contradiction' else 1)
            if name == 'contradiction':
                self.contradiction_index = int(idx)

    @contextmanager
    def stage_scope(self, prefix):
        """Attribute the NLI timing stages inside this block to ``prefix``.

        ``with ellm.stage_scope('se'):`` records "se/nli/tokenize" and
        "se/nli/forward" instead of the bare "nli/*" stages, so the same model
        instance can serve several estimators without mixing their costs.
        """
        previous = self.stage_prefix
        self.stage_prefix = f'{prefix}/' if prefix else ''
        try:
            yield self
        finally:
            self.stage_prefix = previous

    @contextmanager
    def pair_cache(self, enabled=True):
        """Score each distinct ``(premise, hypothesis)`` pair at most once in this block.

        A compute optimization only: a pair already scored inside the block is
        served from the cache instead of being pushed through the model again --
        the same pair through the same model is deterministic. Meant to be entered
        *per generation*; nesting is allowed and the outer cache is restored on
        exit. ``enabled=False`` is a no-op block.
        """
        previous = self._pair_cache
        self._pair_cache = {} if enabled else None
        try:
            yield self
        finally:
            self._pair_cache = previous

    @torch.inference_mode()
    def _score_pairs(self, batch_pairs, batch_size=None):
        """Full NLI distribution per pair -- the single scoring path of this class.

        Pairs are deduplicated (against the :meth:`pair_cache` when one is active,
        and always within the call), the remainder are length-sorted so each batch
        pads to its own longest pair, and the results are restored to the caller's
        order.

        Returns
        -------
        np.ndarray
            ``(len(batch_pairs), 3)`` float array whose columns are indexed by
            *this repo's* labels: 0 = contradiction, 1 = neutral, 2 = entailment
            (see ``uncertainty.semantic_classes``). A label the
            checkpoint does not have keeps its column at 0.0.
        """
        if not batch_pairs:
            return np.zeros((0, 3), dtype=float)

        batch_size = batch_size or self.batch_size
        cache = self._pair_cache
        out = np.zeros((len(batch_pairs), 3), dtype=float)

        # Distinct pairs still needing a forward pass, in first-seen order, and
        # where each caller-side position reads its result from.
        todo, todo_index, pending = [], {}, []
        for i, pair in enumerate(batch_pairs):
            key = (pair[0], pair[1])
            if cache is not None and key in cache:
                out[i] = cache[key]
                continue
            slot = todo_index.get(key)
            if slot is None:
                slot = len(todo)
                todo.append(key)
                todo_index[key] = slot
            pending.append((i, slot))

        if not todo:
            return out

        # Length-sorted order: keeps padding within a batch tight.
        order = sorted(range(len(todo)), key=lambda i: len(todo[i][0]) + len(todo[i][1]))
        scored = np.zeros((len(todo), 3), dtype=float)
        # Model label position -> this repo's label index (0/1/2).
        columns = [self.label_values[idx] for idx in sorted(self.label_values)]

        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            first = [todo[i][0] for i in idx]
            second = [todo[i][1] for i in idx]
            with _maybe_track(self.timer, f'{self.stage_prefix}nli/tokenize', len(idx)):
                enc = self.tokenizer(first, second, truncation="longest_first", padding=True,
                                     max_length=self.max_length, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
            with _maybe_track(self.timer, f'{self.stage_prefix}nli/forward', len(idx)):
                logits = self.model(**enc).logits.float()
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
            for pos, i in enumerate(idx):
                for model_col, repo_col in enumerate(columns):
                    scored[i, repo_col] = probs[pos, model_col]

        for i, slot in pending:
            out[i] = scored[slot]
        if cache is not None:
            for key, slot in todo_index.items():
                cache[key] = scored[slot]

        return out

    def check_implication_batch(self, batch_pairs, batch_size=None):
        """
        Runs NLI inference on a batch of sentence pairs and returns
        entailment labels and contradiction scores.

        A view on :meth:`_score_pairs`, which does the batched forward passes (the
        original implementation handed a list to a HuggingFace ``pipeline`` with
        the default ``batch_size=1``, i.e. one forward pass per pair).

        Parameters
        ----------
        batch_pairs : list of tuple of str List of (alternative1, alternative2) pairs to classify.
        batch_size : int or None, optional
            Overrides the instance batch size for this call.

        Returns
        -------
        labels : list of int
            Predicted NLI label for each pair:
            2 = entailment, 1 = neutral, 0 = contradiction.
        scores : list of float
            Contradiction score (probability) for each pair,
            regardless of the predicted label.
        """
        probs = self._score_pairs(batch_pairs, batch_size)
        labels = self.labels_from_probs(probs)
        # Column 0 = contradiction; it stays 0.0 for a checkpoint without that
        # label, which is the fallback this method has always returned.
        scores = probs[:, 0].tolist()
        return labels, scores

    def labels_from_probs(self, probs):
        """Argmax label(s) for distributions already in this repo's label coding.

        Split out of :meth:`check_implication_batch` so that a consumer holding
        distributions from elsewhere resolves them to labels through *exactly* the
        same rule, rather than a second argmax that agrees almost always and
        differs on ties.

        The argmax is taken over the columns in the *model's* order and mapped
        through id2label. Arg-maxing the repo-ordered columns instead would agree
        on every real distribution but resolve an exact tie toward a different
        label, so the model order is kept.

        Parameters
        ----------
        probs : np.ndarray
            ``(3,)`` for a single pair or ``(k, 3)`` for a batch, columns indexed
            by this repo's labels (0 = contradiction, 1 = neutral, 2 = entailment).

        Returns
        -------
        int | list of int
            The label, or one per row for a 2-D input.
        """
        probs = np.asarray(probs)
        model_order = [self.label_values[idx] for idx in sorted(self.label_values)]
        if probs.ndim == 1:
            return self.label_values[int(probs[model_order].argmax())]
        best = probs[:, model_order].argmax(axis=-1).tolist()
        return [self.label_values[b] for b in best]

    def check_probs_batch(self, batch_pairs, batch_size=None):
        """
        Full NLI probability distribution per pair, in this repo's label coding.

        :meth:`check_implication_batch` collapses the distribution to an argmax
        label plus the contradiction probability; this hands the whole simplex over
        unreduced. Both methods run the same forward pass through
        :meth:`_score_pairs` and share its cache.

        Parameters
        ----------
        batch_pairs : list of tuple of str
            List of (premise, hypothesis) pairs to score.
        batch_size : int or None, optional
            Overrides the instance batch size for this call.

        Returns
        -------
        np.ndarray
            ``(len(batch_pairs), 3)`` float array, columns indexed by this repo's
            labels: 0 = contradiction, 1 = neutral, 2 = entailment.
        """
        return self._score_pairs(batch_pairs, batch_size)
