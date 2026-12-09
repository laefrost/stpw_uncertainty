"""Which dimensions of a two-view encoding carry which geometry.

An encoder finetuned by ``finetuning.matryoshka_nested`` produces ONE embedding
holding two geometries: an *attribute* / aboutness view and a *meaning* / agreement
view. Two layouts exist, and the layout decides where each view sits -- at
training time (which block each rung of the loss shapes) and at inference time
(which block each kernel reads). The two have to agree, so the rule lives here
and every consumer imports it.

    nested    attribute [0:attribute_dim]   meaning [0:model_dim]

        The Matryoshka layout: the attribute view is a *prefix* of the meaning view.
        The meaning objective therefore also reshapes the attribute block, and the
        two rungs interact -- for a contradiction pair the attribute rung wants
        ``<a1,b1> = |a1||b1|`` while the meaning rung wants
        ``<a1,b1> + <a2,b2> = 0``, so the increment block has to *cancel* the
        prefix: "far" means antipodal, not orthogonal. Every contradiction of the
        same attribute is then pushed toward the same direction in the increment.

    disjoint  attribute [0:attribute_dim]   meaning [attribute_dim:model_dim]

        One block per view. The two objectives still share the encoder body --
        that coupling no slicing can remove -- but no output dimension carries
        both, so neither geometry constrains the other and "far" is plain
        orthogonality, satisfiable by a whole subspace rather than one ray.

The attribute block is ``[0:attribute_dim]`` under both layouts; only the meaning block
moves. Anything reading the attribute view alone (the clustering kernel, the
dispersion threshold) is therefore layout-independent.
"""

from __future__ import annotations

import numpy as np

#: Width of the attribute / aboutness block. Shared by both layouts and by the
#: inference-side slicing, so a checkpoint trained with a different width has to
#: be read with a matching ``attribute_dim`` everywhere.
ATTRIBUTE_DIM = 256

LAYOUTS = ('nested', 'disjoint')


def embedding_layout(model_id) -> str | None:
    """The view layout a checkpoint was trained with, or ``None`` for one view.

    Keyed off the checkpoint's run name, which the encoder training script builds
    from its ``kernel_task`` and ``loss_type`` settings. ``'disjoint'`` is tested first: a run
    named ``--kernel_task nested --loss_type cosine_disjoint`` carries both words
    and the loss is what decided the geometry.
    """
    name = str(model_id)
    if 'tune' not in name:
        return None
    if 'disjoint' in name:
        return 'disjoint'
    if 'nested' in name:
        return 'nested'
    return None


def view_slices(layout: str, model_dim: int, attribute_dim: int = ATTRIBUTE_DIM):
    """``(attribute_slice, meaning_slice)``, each a ``(start, end)`` pair."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}.")
    model_dim, attribute_dim = int(model_dim), int(attribute_dim)
    if attribute_dim >= model_dim:
        raise ValueError(
            f"attribute_dim {attribute_dim} leaves no room in a {model_dim}-dimensional "
            f"embedding (nested needs attribute_dim < model_dim; disjoint needs a "
            f"non-empty [{attribute_dim}:{model_dim}] block).")
    attribute = (0, attribute_dim)
    meaning = (0, model_dim) if layout == 'nested' else (attribute_dim, model_dim)
    return attribute, meaning


def _row_norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def split_views(embeddings: np.ndarray, layout: str, attribute_dim: int = ATTRIBUTE_DIM):
    """Cut a batch of encodings into ``(attribute, meaning)``, each row-normalized.

    The training loss normalizes every block before taking its cosine, so the
    downstream kernels have to see the same vectors. Renormalizing is a no-op for
    a cosine kernel but not for the RBF ones (``DEFAULT_EVAL_METRICS`` sweeps
    gamma), and a disjoint meaning block is never unit-norm to begin with.
    """
    embeddings = np.asarray(embeddings)
    (cs, ce), (ms, me) = view_slices(layout, embeddings.shape[1], attribute_dim)
    return _row_norm(embeddings[:, cs:ce]), _row_norm(embeddings[:, ms:me])
