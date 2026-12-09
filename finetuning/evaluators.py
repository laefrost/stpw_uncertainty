"""Checkpoint-selection scores for the finetuned encoders.

Both evaluators score a model by how far apart it places the NLI classes of held-out
(prefix, alternative prefix) pairs in cosine space; the trainer keeps the checkpoint
with the widest separation (``metric_for_best_model`` with ``greater_is_better``).

``MarginEvaluator``       one view, scores already remapped by the kernel task
``NestedMarginEvaluator`` both views of a two-view encoding, raw labels {-1, 0, 1}
"""
from __future__ import annotations

import logging
from typing import Dict, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from sentence_transformers.evaluation import SentenceEvaluator

from finetuning.losses import CONTRA, ENTAIL, NEUTRAL, as_block

logger = logging.getLogger(__name__)


def l2_distance(x: Tensor, y: Tensor) -> Tensor:
    """Euclidean distance between paired rows of x and y."""
    return torch.sqrt(torch.sum((x - y) ** 2, dim=-1) + 1e-8)


def rbf_distance(x: Tensor, y: Tensor, sigma: float = 1.0) -> Tensor:
    """Distance derived from the RBF kernel: ``1 - exp(-||x - y||^2 / (2 sigma^2))``."""
    sq_dist = torch.sum((x - y) ** 2, dim=-1)
    return 1.0 - torch.exp(-sq_dist / (2 * sigma ** 2))


def _pooled_std(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    return float(np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1))
                         / (na + nb - 2) + 1e-12))


class MarginEvaluator(SentenceEvaluator):
    """Separation of the target classes of one view in similarity space.

    ``scores`` are the *remapped* targets (``finetuning.data.apply_kernel_task``), so the
    classes are named by their target: ``close`` (1), ``far`` (0) and, for a
    ``contradiction`` task, ``middle`` (sqrt(2)/2).

    * a ``dispersion`` task has two classes and ``margin = mean sim(close) - mean sim(far)``;
    * a ``contradiction`` task has three, and ``margin`` is the geometric mean of the two
      gaps ``sim(close) - sim(middle)`` and ``sim(middle) - sim(far)``, each in pooled-std
      units, or NaN when a gap has the wrong sign.

    A negative dispersion margin is kept as a number rather than NaN on purpose: NaN
    never compares greater than anything, so a NaN-scored first eval would leave
    ``best_model_checkpoint`` unset and ``load_best_model_at_end`` would silently
    restore nothing.

    ``prompt`` is prepended to every sentence before encoding (Gemma encoders) and
    must match the prompt used in training.
    """

    def __init__(self, sentences1: list[str], sentences2: list[str], scores: Iterable[float],
                 metric: str = "cosine", sigma: float = 1.0, loss_type: str = "cosine_attribute",
                 kernel_task: str = "attribute_dispersion", prompt: str = None) -> None:
        super().__init__()
        self.sentences1 = list(sentences1)
        self.sentences2 = list(sentences2)
        self.scores = np.asarray([float(s) for s in scores])
        self.metric = metric
        self.sigma = sigma
        self.loss_type = loss_type
        self.kernel_task = kernel_task
        self.prompt = prompt
        self.greater_is_better = True
        self.primary_metric = "margin"

    def _similarities(self, model) -> np.ndarray:
        e1 = model.encode(self.sentences1, convert_to_tensor=True, show_progress_bar=False,
                          prompt=self.prompt)
        e2 = model.encode(self.sentences2, convert_to_tensor=True, show_progress_bar=False,
                          prompt=self.prompt)
        if self.metric == "l2":
            sim = -l2_distance(e1, e2)
        elif self.metric == "cosine":
            sim = F.cosine_similarity(e1, e2, dim=1)
        else:
            sim = torch.exp(-rbf_distance(e1, e2, sigma=self.sigma))
        return sim.detach().cpu().numpy()

    def __call__(self, model, output_path: str = None, epoch: int = -1,
                 steps: int = -1) -> Dict[str, float]:
        sim = self._similarities(model)
        three_way = "contradiction" in self.kernel_task
        classes = ([(1.0, "close"), (np.sqrt(2) / 2, "middle"), (0.0, "far")] if three_way
                   else [(1.0, "close"), (0.0, "far")])
        mean_sim, stds, instances = {}, {}, {}
        for value, key in classes:
            mask = np.isclose(self.scores, value)
            mean_sim[key] = float(sim[mask].mean()) if mask.any() else float("nan")
            stds[key] = float(sim[mask].std()) if mask.any() else float("nan")
            instances[key] = sim[mask] if mask.any() else np.array([])

        if three_way:
            gap_cm = ((mean_sim["close"] - mean_sim["middle"])
                      / _pooled_std(instances["close"], instances["middle"]))
            gap_mf = ((mean_sim["middle"] - mean_sim["far"])
                      / _pooled_std(instances["middle"], instances["far"]))
            margin = float(np.sqrt(gap_cm * gap_mf)) if gap_cm > 0 and gap_mf > 0 else float("nan")
            if np.isnan(margin):
                logger.warning(f"Negative margin: gap(close->middle)={gap_cm:.4f}, "
                               f"gap(middle->far)={gap_mf:.4f}; the classes are not ordered "
                               f"as the kernel task expects.")
            logger.info(f"margin eval - sim(close)={mean_sim['close']:.4f} "
                        f"sim(middle)={mean_sim['middle']:.4f} sim(far)={mean_sim['far']:.4f} "
                        f"gap(close->middle)={gap_cm:.4f} gap(middle->far)={gap_mf:.4f} "
                        f"margin={margin:.4f}")
            metrics = {"margin": float(margin), "margin_close_middle": float(gap_cm),
                       "margin_middle_far": float(gap_mf)}
        else:
            margin = mean_sim["close"] - mean_sim["far"]
            if margin < 0:
                logger.warning(f"Negative margin {margin:.4f}: the far class is closer than "
                               f"the close class.")
            logger.info(f"margin eval - sim(close)={mean_sim['close']:.4f} "
                        f"std={stds['close']:.4f}, sim(far)={mean_sim['far']:.4f} "
                        f"std={stds['far']:.4f}, margin={margin:.4f}")
            metrics = {"margin": float(margin)}
        for key in mean_sim:
            metrics[f"sim_{key}"] = mean_sim[key]
            metrics[f"std_{key}"] = stds[key]
        return self.prefix_name_to_metrics(metrics, "margin")


class NestedMarginEvaluator(SentenceEvaluator):
    """Evaluate a two-view model on BOTH geometries at once.

    Encodes each pair once at full dimension, then measures the separation on each
    view's block using the raw NLI labels {-1, 0, 1}:

      attribute_margin (attribute block) mean cos over {E, C} pairs - mean cos over {N}
      meaning_margin   (meaning block)   mean cos over {E} pairs - mean cos over {N, C}
      combined = min(attribute_margin, meaning_margin)   (the checkpoint-selection score,
                 so one view collapsing cannot be bought back by the other)

    ``attribute_dim`` / ``meaning_dim`` take a prefix width or an explicit ``(start, end)``
    block; pass what ``utils.nested_views.view_slices`` returns. The metric prefix
    stays ``nested`` for both layouts (``metric_for_best_model="eval_nested_combined"``).
    """

    def __init__(self, sentences1: list[str], sentences2: list[str], labels: Iterable[float],
                 attribute_dim: object = 128, meaning_dim: object = 256, name: str = "nested",
                 prompt: str = None) -> None:
        super().__init__()
        self.sentences1 = list(sentences1)
        self.sentences2 = list(sentences2)
        self.labels = np.asarray([float(x) for x in labels]).reshape(-1)
        self.attribute_block = as_block(attribute_dim)
        self.meaning_block = as_block(meaning_dim)
        self.name = name
        self.prompt = prompt
        self.primary_metric = "combined"
        self.greater_is_better = True

    @staticmethod
    def _cos_at(e1: Tensor, e2: Tensor, block: tuple[int, int]) -> np.ndarray:
        start, end = block
        a = F.normalize(e1[:, start:end], p=2, dim=1)
        b = F.normalize(e2[:, start:end], p=2, dim=1)
        return F.cosine_similarity(a, b, dim=1).detach().cpu().numpy()

    def __call__(self, model, output_path=None, epoch=-1, steps=-1) -> dict:
        e1 = model.encode(self.sentences1, convert_to_tensor=True, show_progress_bar=False,
                          prompt=self.prompt)
        e2 = model.encode(self.sentences2, convert_to_tensor=True, show_progress_bar=False,
                          prompt=self.prompt)
        is_e, is_n, is_c = (self.labels == ENTAIL, self.labels == NEUTRAL, self.labels == CONTRA)

        def _mean(vec, mask):
            return float(vec[mask].mean()) if mask.any() else float("nan")

        cos_attribute = self._cos_at(e1, e2, self.attribute_block)
        cos_meaning = self._cos_at(e1, e2, self.meaning_block)
        attribute_ec, attribute_n = _mean(cos_attribute, is_e | is_c), _mean(cos_attribute, is_n)
        mean_e, mean_nc = _mean(cos_meaning, is_e), _mean(cos_meaning, is_n | is_c)
        attribute_margin = attribute_ec - attribute_n
        meaning_margin = mean_e - mean_nc
        combined = min(attribute_margin, meaning_margin)
        logger.info(f"[{self.attribute_block}/{self.meaning_block}] attribute: cos(E,C)={attribute_ec:.4f} "
                    f"cos(N)={attribute_n:.4f} margin={attribute_margin:.4f} | meaning: cos(E)={mean_e:.4f} "
                    f"cos(N,C)={mean_nc:.4f} margin={meaning_margin:.4f} | combined={combined:.4f}")
        metrics = {"combined": float(combined), "attribute_margin": float(attribute_margin),
                   "meaning_margin": float(meaning_margin), "attribute_cos_ec": float(attribute_ec),
                   "attribute_cos_n": float(attribute_n), "meaning_cos_e": float(mean_e),
                   "meaning_cos_nc": float(mean_nc)}
        return self.prefix_name_to_metrics(metrics, self.name)
