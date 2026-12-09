"""The two-view (Matryoshka) loss: a different objective on each block of ONE embedding.

Setup for NLI-style (prefix, alternative prefix) pairs:

    "attribute / aboutness"  (attribute_dispersion targets)
        entailment AND contradiction sit close to the attribute,
        neutral is far.                          E = C  <  N   (distance)

    "meaning / agreement"    (meaning_dispersion targets)
        entailment sits close to the attribute, neutral AND
        contradiction are both far.              E  <  N = C   (distance)

Both objectives share ONE forward pass through the encoder; the loss is applied
to each view's block of the same embedding and summed (weighted). Which block is
which is the *layout*, defined once in ``utils.nested_views`` because the training
loss and the downstream kernels have to cut the encoding the same way:

    nested    attribute [0:256]   meaning [0:768]     (Matryoshka: attribute is a prefix)
    disjoint  attribute [0:256]   meaning [256:768]   (one block per view)

Under ``nested`` the two rungs interact: for a contradiction pair the attribute rung
drives ``<a1,b1>`` to ``|a1||b1|`` while the meaning rung drives ``<a1,b1> + <a2,b2>``
to 0, so the increment block must *cancel* the prefix -- "far" there means
antipodal, not orthogonal. Under ``disjoint`` no dimension carries both geometries,
so "far" is plain orthogonality, satisfiable by a whole subspace. The encoder body
is still shared; that coupling no slicing can remove.

The one-view losses (``CosineSimilarityLoss`` on a remapped ``score``) come from
sentence-transformers directly; see ``finetune_embedding.py``.
"""
from __future__ import annotations

import logging
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, Tensor
from sentence_transformers import SentenceTransformer

from utils.nested_views import ATTRIBUTE_DIM, view_slices

logger = logging.getLogger(__name__)

# Raw NLI label convention used throughout: entailment 1, neutral 0, contradiction -1.
ENTAIL, NEUTRAL, CONTRA = 1.0, 0.0, -1.0
_SQRT2_2 = float(np.sqrt(2) / 2)


def kernel_target(labels: Tensor, kernel_task: str) -> Tensor:
    """Map raw NLI labels {-1, 0, 1} to cosine-similarity targets in [0, 1].

    Tensor twin of ``finetuning.data.apply_kernel_task``, so a single raw label can
    be turned into whichever geometry a given block should learn. High target =
    the pair should be CLOSE (high cosine); low target = FAR.
    """
    lab = labels.view(-1).float()
    if kernel_task == "attribute_dispersion":
        return (lab != NEUTRAL).float()          # E = C close (1), N far (0)
    if kernel_task == "meaning_dispersion":
        return (lab == ENTAIL).float()           # E close (1), N = C far (0)
    if kernel_task == "meaning_contradiction":   # E(1) > N(sqrt2/2) > C(0)
        t = torch.full_like(lab, _SQRT2_2)
        t[lab == ENTAIL] = 1.0
        t[lab == CONTRA] = 0.0
        return t
    if kernel_task == "attribute_contradiction":  # E(1) > C(sqrt2/2) > N(0)
        t = torch.zeros_like(lab)
        t[lab == ENTAIL] = 1.0
        t[lab == CONTRA] = _SQRT2_2
        return t
    return lab  # 'og' / unknown: the labels are already cosine targets


def as_block(spec) -> tuple[int, int]:
    """``(start, end)`` from either a prefix width or an explicit block.

    An int means the prefix ``[0:spec]`` (the nested layout's spelling); a pair is
    taken as ``(start, end)``, which is what a disjoint layout needs.
    """
    if isinstance(spec, (tuple, list)):
        start, end = int(spec[0]), int(spec[1])
    else:
        start, end = 0, int(spec)
    if end <= start or start < 0:
        raise ValueError(f"Empty or negative dimension block {(start, end)}.")
    return start, end


def levels_for_layout(layout: str, model_dim: int, attribute_dim: int = ATTRIBUTE_DIM,
                      attribute_weight: float = 1.0, meaning_weight: float = 1.0):
    """The two ``MatryoshkaKernelLoss`` levels a layout asks for."""
    attribute_block, meaning_block = view_slices(layout, model_dim, attribute_dim)
    return [(attribute_block, "attribute_dispersion", attribute_weight),
            (meaning_block, "meaning_dispersion", meaning_weight)]


class MatryoshkaKernelLoss(nn.Module):
    """Per-block cosine-MSE loss for two-view embeddings.

    For each ``(block, kernel_task, weight)`` level: cut both embeddings down to
    ``block``, compute the cosine similarity, and MSE it against the target geometry
    derived from the RAW label by ``kernel_task``. Losses are summed over levels
    (weighted).

    * A level's block is either an int (the prefix ``[0:dim]``) or a ``(start, end)``
      pair; build them with :func:`levels_for_layout`.
    * Cosine is scale-invariant, so slicing is exactly "use the direction of that
      block". The inference side still renormalises each block, because its RBF
      kernels are not scale-invariant (``utils.nested_views.split_views``).
    * Expects raw scalar labels in {-1, 0, 1}: load the pairs with
      ``kernel_task='nested'`` / ``'disjoint'`` so ``score`` is left untransformed.
    """

    def __init__(self, model: SentenceTransformer,
                 levels: Sequence[tuple[object, str, float]] = (
                     (128, "attribute_dispersion", 1.0),
                     (256, "meaning_dispersion", 1.0))) -> None:
        super().__init__()
        self.model = model
        self.levels = [(as_block(b), str(k), float(w)) for b, k, w in levels]

        emb_dim = model.get_sentence_embedding_dimension()
        max_end = max(end for (_, end), _, _ in self.levels)
        if max_end > emb_dim:
            raise ValueError(f"Requested block end {max_end} exceeds the model's embedding "
                             f"dimension {emb_dim}. Pick blocks within [0, {emb_dim}) "
                             f"(all-MiniLM-L6-v2 is 384), or use a wider encoder.")
        covered = np.zeros(emb_dim, dtype=bool)
        for (start, end), _, _ in self.levels:
            covered[start:end] = True
        if not covered.all():
            logger.warning(f"{int((~covered).sum())} of {emb_dim} dims are in no level and so "
                           f"receive no gradient (first uncovered: {int(np.argmin(covered))}). "
                           f"Widen a block so the levels cover the whole vector.")
        self.mse = nn.MSELoss()

    def forward(self, sentence_features: Iterable[dict], labels: Tensor) -> Tensor:
        emb_a = self.model(sentence_features[0])["sentence_embedding"]
        emb_b = self.model(sentence_features[1])["sentence_embedding"]
        if labels.ndim == 2:  # packed as [B, k]: the raw label is column 0
            labels = labels[:, 0]
        loss = emb_a.new_zeros(())
        for (start, end), ktask, weight in self.levels:
            a = F.normalize(emb_a[:, start:end], p=2, dim=1)
            b = F.normalize(emb_b[:, start:end], p=2, dim=1)
            cos = F.cosine_similarity(a, b, dim=1)
            target = kernel_target(labels, ktask).to(cos.dtype)
            loss = loss + weight * self.mse(cos, target)
        return loss
