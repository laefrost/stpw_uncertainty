"""Keep LoRA adapters of finetuned SentenceTransformers from silently vanishing.

sentence-transformers 5.x / transformers 5.x write ``adapter_model.safetensors`` with
PEFT's wrapper prefix (``base_model.model.``) on every key, but ``load_adapter`` looks
the keys up without it. Nothing errors: transformers prints a LOAD REPORT listing the
prefixed keys as UNEXPECTED and the real ones as MISSING, re-initialises the adapter
(``lora_B`` back to zero) and hands back the plain base model. Every downstream number
is then a base-model number.

Two defences, both used by the pipeline:

* :func:`repair_adapter_checkpoint` rewrites the keys on disk so a checkpoint
  round-trips (``python -m utils.peft_adapters <dir> [...]``).
* :func:`ensure_adapter_weights` checks, right after ``SentenceTransformer(dir)``,
  that the live LoRA tensors equal the ones in the file -- and copies them in when
  the loader dropped them. It raises if the file cannot be matched to the model, so
  a tuned embedder can never quietly degrade to its base model again.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

logger = logging.getLogger(__name__)

PEFT_SAVE_PREFIX = "base_model.model."
ADAPTER_WEIGHTS = "adapter_model.safetensors"


def repair_adapter_checkpoint(path, adapter_name: str = "default") -> bool:
    """Rewrite every adapter weight file under ``path`` with loader-compatible keys.

    Strips ``base_model.model.`` (what ``save_pretrained`` prepends) and a stray
    ``.<adapter_name>`` segment (a raw PeftModel state dict) -- see
    :func:`canonical_adapter_key`. Returns True if anything was rewritten. Files
    whose keys are already canonical are left untouched, so the call is idempotent.
    """
    changed = False
    for f in sorted(Path(path).glob(f"**/{ADAPTER_WEIGHTS}")):
        state_dict = load_file(f)
        fixed = {canonical_adapter_key(k, adapter_name): v for k, v in state_dict.items()}
        if list(fixed) == list(state_dict):
            continue
        if len(fixed) != len(state_dict):
            raise RuntimeError(f"{f}: keys collide after normalisation; not rewriting.")
        save_file(fixed, f, metadata={"format": "pt"})
        logger.info(f"Repaired adapter keys in {f}")
        changed = True
    return changed


def find_adapter_weights(model_dir) -> Path | None:
    """The adapter weight file of a local SentenceTransformer directory, if any.

    sentence-transformers 5.x saves the first module at the root; older layouts put
    it in a module folder such as ``0_Transformer``. Trainer checkpoints living
    inside a run directory are not the run's adapter and are ignored.
    """
    d = Path(str(model_dir))
    if not d.is_dir():
        return None
    if (d / ADAPTER_WEIGHTS).exists():
        return d / ADAPTER_WEIGHTS
    for f in sorted(d.glob(f"*/{ADAPTER_WEIGHTS}")):
        if not f.parent.name.startswith("checkpoint-"):
            return f
    return None


def canonical_adapter_key(key: str, adapter_name: str = "default") -> str:
    """Name a LoRA tensor independently of how it was wrapped when saved or loaded.

    ``base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight`` (a raw
    PeftModel state dict), ``base_model.model.layers.0...lora_A.weight`` (what
    ``save_pretrained`` writes) and ``layers.0...lora_A.default.weight`` (the live
    parameter of a transformers-integrated model) all map to
    ``layers.0.self_attn.q_proj.lora_A.weight``.
    """
    while key.startswith(PEFT_SAVE_PREFIX):
        key = key[len(PEFT_SAVE_PREFIX):]
    return key.replace(f".{adapter_name}.", ".")


def _match_live_parameter(file_key: str, live: dict[str, torch.nn.Parameter]):
    """Find the live parameter for a canonical file key, tolerating a wrapper prefix.

    Exact match first; otherwise peel leading segments off the file key (a base model
    saved under ``model.`` while the encoder itself is loaded) or off the live names
    (``auto_model`` wrapped in a PeftModel) until the names agree.
    """
    if file_key in live:
        return file_key, live[file_key]
    for name, param in live.items():
        if name.endswith("." + file_key) or file_key.endswith("." + name):
            return name, param
    return None, None


def ensure_adapter_weights(model, model_dir, adapter_name: str = "default") -> bool:
    """Make sure the LoRA weights in ``model`` are the ones saved under ``model_dir``.

    Args:
        model: a loaded ``SentenceTransformer`` (its first module must expose
            ``auto_model``), or any ``torch.nn.Module`` holding the LoRA layers.
        model_dir: the directory the model was loaded from. Anything that is not a
            local directory with an adapter file (hub ids, base models, full
            finetunes) is left alone.

    Returns True if the live weights had to be replaced by the file's, False if the
    loader had already got them right (or there is no adapter to check).

    Raises RuntimeError when the file and the model cannot be reconciled -- a key in
    the file that matches no LoRA parameter, or a LoRA parameter the file does not
    cover -- because either means the tuned embedder is not what is being run.
    """
    weights = find_adapter_weights(model_dir)
    if weights is None:
        return False

    module = model
    first = None
    try:
        first = model[0]
    except (TypeError, IndexError, KeyError):
        pass
    if first is not None and hasattr(first, "auto_model"):
        module = first.auto_model

    live = {canonical_adapter_key(n, adapter_name): p
            for n, p in module.named_parameters() if "lora_" in n}
    if not live:
        raise RuntimeError(
            f"{weights} holds a LoRA adapter but the loaded model has no LoRA parameters -- "
            f"the adapter was not attached at all ({type(module).__name__}).")

    saved = {canonical_adapter_key(k, adapter_name): v for k, v in load_file(weights).items()}
    lora_saved = {k: v for k, v in saved.items() if "lora_" in k}

    matched, unmatched, stale = {}, [], []
    for key, tensor in lora_saved.items():
        name, param = _match_live_parameter(key, live)
        if param is None:
            unmatched.append(key)
            continue
        matched[name] = (param, tensor)
        if param.shape != tensor.shape:
            raise RuntimeError(
                f"{weights}: {key} has shape {tuple(tensor.shape)} but the model expects "
                f"{tuple(param.shape)} -- adapter and base model do not belong together.")
        if not torch.allclose(param.detach().float().cpu(), tensor.float()):
            stale.append(name)
    uncovered = sorted(set(live) - set(matched))
    if unmatched or uncovered:
        raise RuntimeError(
            f"Cannot reconcile {weights} with the loaded model. "
            f"{len(unmatched)} saved keys match no LoRA parameter "
            f"(e.g. {unmatched[:3]}); {len(uncovered)} LoRA parameters are not in the file "
            f"(e.g. {uncovered[:3]}).")

    if stale:
        with torch.no_grad():
            for name in stale:
                param, tensor = matched[name]
                param.copy_(tensor.to(device=param.device, dtype=param.dtype))
        logger.warning(
            f"The loader dropped {len(stale)}/{len(matched)} LoRA tensors of '{model_dir}' "
            f"(transformers' LOAD REPORT above lists them as MISSING/UNEXPECTED); they were "
            f"copied in from {weights.name}. Repair the checkpoint on disk with "
            f"`python -m utils.peft_adapters {model_dir}` so this stops happening.")

    lora_b = sum(float(t.abs().sum()) for k, t in lora_saved.items() if "lora_B" in k)
    if lora_b == 0.0:
        logger.warning(f"Adapter '{model_dir}' has lora_B == 0 everywhere: it was never "
                       f"trained (or saved before training) and embeds like its base model.")
    else:
        logger.info(f"Adapter '{model_dir}' verified: {len(matched)} LoRA tensors active, "
                    f"sum|lora_B| = {lora_b:.4g}.")
    return bool(stale)


def main(argv=None) -> int:
    """``python -m utils.peft_adapters DIR [DIR ...]`` -- repair every adapter below each DIR."""
    logging.basicConfig(format="%(levelname)s %(message)s", level=logging.INFO)
    paths = argv if argv is not None else sys.argv[1:]
    if not paths:
        print(__doc__)
        return 2
    repaired = 0
    for p in paths:
        if not Path(p).exists():
            logger.error(f"{p}: no such directory")
            return 1
        repaired += repair_adapter_checkpoint(p)
    logger.info(f"Rewrote adapter files under {repaired} of {len(paths)} directories." if repaired
                else "All adapter files already have loader-compatible keys.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
