"""Half-precision casting for the pipeline's encoders.

``--emb_fp16`` halves the sentence-transformer encoders on CUDA.
Gemma-family encoders (``google/embeddinggemma-300m`` and its LoRA finetunes)
cannot run in float16: their activations overflow the fp16 range and *every*
embedding comes back NaN.  Downstream that shows up as sklearn's ``ValueError: Input contains NaN``
from ``cosine_similarity`` inside the VNE kernel.  bfloat16 has the same cost as
fp16 and the exponent range of fp32, so Gemma encoders are cast to bfloat16
instead (and left in float32 on GPUs without bfloat16 support); every other
encoder keeps the fp16 it always had.

``to_half_precision`` is the single entry point (``models.embedders.load_embedder``).
"""

import logging

import torch


def is_gemma(model, model_id=None):
    """Whether ``model`` (or the id it was loaded from) is a Gemma-family model.

    The id is checked first (tuned checkpoints keep 'gemma' in their directory
    name); a loaded model is recognised through the ``model_type`` of any
    transformers config it carries, so a renamed checkpoint is caught as well.
    """
    if model_id is not None and 'gemma' in str(model_id).lower():
        return True
    if model is None:
        return False
    for module in model.modules():
        model_type = getattr(getattr(module, 'config', None), 'model_type', None)
        if isinstance(model_type, str) and 'gemma' in model_type.lower():
            return True
    return False


def _cuda_bf16_supported():
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def half_dtype(model, model_id=None, device=None):
    """The dtype ``model`` runs in when half precision is requested on ``device``.

    float16 for everything but Gemma; bfloat16 for Gemma on a CUDA device that
    supports it; float32 (i.e. no cast) for Gemma anywhere else.
    """
    if not is_gemma(model, model_id):
        return torch.float16
    if device is None:
        device = next(model.parameters()).device
    if str(device).startswith('cuda') and _cuda_bf16_supported():
        return torch.bfloat16
    return torch.float32


def to_half_precision(model, model_id=None, fp16=True, device=None):
    """Cast ``model`` to reduced precision for ``fp16=True`` on CUDA.

    Returns the dtype the model now runs in.  Nothing happens (and the current
    dtype is returned) when ``fp16`` is off, off CUDA, or when the model is already
    below float32 -- re-halving a bfloat16 Gemma model would put it right back into
    the NaN-producing float16.
    """
    params = list(model.parameters())
    current = params[0].dtype if params else torch.float32
    if device is None:
        device = params[0].device if params else 'cpu'
    if not fp16 or not str(device).startswith('cuda'):
        return current
    if current != torch.float32:
        logging.info(f"Model '{model_id}' already runs in {current}; not re-casting for fp16.")
        return current
    target = half_dtype(model, model_id, device)
    if target == torch.float32:
        logging.warning(f"Model '{model_id}' is a Gemma model, which overflows to NaN in float16, "
                        f"and {device} reports no bfloat16 support; keeping it in float32.")
        return current
    model.to(target)
    if target == torch.bfloat16:
        logging.info(f"Model '{model_id}' is a Gemma model: running in bfloat16 instead of float16 "
                     f"on {device} (float16 overflows to NaN for Gemma).")
    return target
