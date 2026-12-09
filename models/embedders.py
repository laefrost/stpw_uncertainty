"""Sentence-transformer encoders shared by the post-hoc pipeline and the decoders.

``load_embedder`` / ``encode_batched`` are what ``compute_uncertainty.py`` embeds the
alternatives with (adapter check, Gemma task prefix, half precision, batched encode);
``load_encoders`` is what ``decode_answers.py`` hands the decoding strategies.
"""
import logging

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# Tuned embedders are LoRA adapters; transformers 5.x can silently drop them at load
# time (see utils/peft_adapters.py), so every loaded embedder is checked against its
# adapter file before anything is encoded.
from utils.peft_adapters import ensure_adapter_weights
from utils.precision import to_half_precision

# EmbeddingGemma expects a task prefix in front of every input, and the gemma LoRA
# adapters are finetuned with it. Every gemma encoder loaded here therefore prepends
# the same prefix, so the attribute/meaning embeddings and the finetuning inputs share one
# input format.
GEMMA_PROMPT_NAME = 'Classification'


def load_embedder(model_id, fp16=False, device=None):
    """Load a SentenceTransformer for ``compute_uncertainty.py`` (left truncation, eval mode).

    ``fp16`` halves the encoder on CUDA; embeddings are cast back to float32 so
    everything downstream is unchanged in dtype.

    ``device`` is handed to SentenceTransformer; ``None`` (the default) keeps its
    own choice -- CUDA, else MPS, else CPU.

    Gemma embedders (base or LoRA-finetuned) get ``default_prompt_name`` set, which
    makes every ``encode`` call through this model prepend the task prefix the model
    was finetuned with -- see GEMMA_PROMPT_NAME.

    LoRA-finetuned embedders are checked against their ``adapter_model.safetensors``
    right after loading: transformers 5.x drops adapters whose keys still carry the
    ``base_model.model.`` save prefix and quietly returns the base model otherwise.
    """
    model = SentenceTransformer(model_id, device=device)
    model.tokenizer.truncation_side = "left"
    model.eval()
    # Verifies (and if need be restores) the LoRA weights of a tuned embedder; raises
    # when the adapter file and the model cannot be reconciled. No-op for base models.
    ensure_adapter_weights(model, model_id)
    if 'gemma' in str(model_id).lower():
        if GEMMA_PROMPT_NAME in model.prompts:
            model.default_prompt_name = GEMMA_PROMPT_NAME
            logging.info(f"Embedding model '{model_id}' prepends the {GEMMA_PROMPT_NAME} prompt "
                         f"{model.prompts[GEMMA_PROMPT_NAME]!r} to every input.")
        else:
            logging.warning(f"Embedding model '{model_id}' looks like a gemma model but defines no "
                            f"'{GEMMA_PROMPT_NAME}' prompt; encoding without a task prefix, which does "
                            f"not match how the gemma adapters are finetuned.")
    # Gemma encoders overflow to NaN in float16 and are cast to bfloat16 instead;
    # everything else gets plain fp16.  See utils/precision.py.
    dtype = to_half_precision(model, model_id, fp16=fp16)
    if dtype != torch.float32:
        logging.info(f"Embedding model '{model_id}' running in {dtype} on {model.device}.")
    return model



def assert_finite_embeddings(ems, model, model_id, what="sentence"):
    """Fail early, with the cause, when an encoder returned non-finite embeddings.

    A NaN embedding poisons every kernel, cluster and score built from it, and the
    first symptom otherwise is sklearn's bare ``Input contains NaN`` deep inside
    the VNE kernel.  The known trigger is a Gemma encoder run in float16.
    """
    ems = np.asarray(ems)
    finite = np.isfinite(ems).all(axis=tuple(range(1, ems.ndim))) if ems.ndim > 1 else np.isfinite(ems)
    if finite.all():
        return
    params = list(model.parameters()) if hasattr(model, 'parameters') else []
    dtype = params[0].dtype if params else 'unknown'
    raise ValueError(
        f"Embedding model '{model_id}' returned {int((~finite).sum())}/{len(finite)} non-finite "
        f"{what} embeddings (encoder dtype: {dtype}). Gemma encoders overflow to NaN in float16: "
        f"load them through load_embedder (which picks bfloat16 for --emb_fp16) or run without "
        f"--emb_fp16.")



def encode_batched(model, sentences, batch_size, model_id):
    """Encode a flat list of sentences in one batched pass.

    The alternatives of a single step (~n sentences) are far too few to saturate a
    GPU, so the pipeline flattens every step of a generation into one ``encode``
    call: the encoder sees full-size batches and sentence-transformers can
    length-sort the whole generation at once, which also cuts padding waste.

    No prompt is passed explicitly: models that need a task prefix carry it as
    ``default_prompt_name`` from load_embedder, so gemma encoders prefix these
    sentences the same way they were finetuned and calibrated.
    """
    if not sentences:
        return np.zeros((0, model.get_sentence_embedding_dimension()), dtype=np.float32)
    
    if "gemma" in model_id:
        ems = model.encode(sentences, normalize_embeddings=True, batch_size=batch_size,
                        show_progress_bar=False, convert_to_numpy=True, prompt_name=GEMMA_PROMPT_NAME)
    else: 
        ems = model.encode(sentences, normalize_embeddings=True, batch_size=batch_size,
                        show_progress_bar=False, convert_to_numpy=True)
    ems = np.asarray(ems, dtype=np.float32)
    assert_finite_embeddings(ems, model, model_id)
    return ems


def load_encoders(args):
    """
    Loads the meaning and attribute encoders for ``decode_answers.py`` and returns them
    as ``texts -> (N, d)`` callables, as expected by ``DecodingLLM.generate_with_strategy``.

    Note that the decoders load the encoders as plain ``SentenceTransformer``
    objects (this is the loader every decoding run used), whereas the post-hoc
    pipeline goes through :func:`load_embedder`.

    Parameters
    ----------
    args : argparse.Namespace
        Optional fields (fall back to defaults when the parser does not
        define them):
        - emb_model_id (str): SentenceTransformer id/path for the meaning
          encoder. Default 'sentence-transformers/all-mpnet-base-v2'.
        - emb_model_id_deltas (str): SentenceTransformer id/path for the attribute
          encoder, e.g. the fine-tuned encoder. Defaults to the meaning
          encoder id (one shared model, two callables) when unset.
        The encoders go to cuda when available. Keeping them on a separate
        device from the LLM is fine -- only numpy arrays cross the boundary.

    Returns
    -------
    embed_meaning, embed_attribute : callable
        Batched encoding functions returning L2-normalizable 2-D arrays.
    """
    meaning_id = getattr(args, 'emb_model_id',
                         'sentence-transformers/all-mpnet-base-v2')
    attribute_id = getattr(args, 'emb_model_id_deltas', None) or meaning_id
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    meaning_model = SentenceTransformer(meaning_id, device=device)
    attribute_model = (meaning_model if attribute_id == meaning_id
                   else SentenceTransformer(attribute_id, device=device))
    logging.info('Encoders loaded (meaning=%s, attribute=%s, device=%s)',
                 meaning_id, attribute_id, device)

    # generate_with_strategy calls these once per decoding step with the N
    # candidate sub-sequences; convert_to_numpy keeps the interface framework-
    # agnostic and normalization is handled inside attribute_conditional_bayes_step.
    if 'gemma' in meaning_id: 
        def embed_meaning(texts):
            return meaning_model.encode(texts, convert_to_numpy=True,
                                        show_progress_bar=False, prompt_name=GEMMA_PROMPT_NAME)

        def embed_attribute(texts):
            return attribute_model.encode(texts, convert_to_numpy=True,
                                    show_progress_bar=False, prompt_name=GEMMA_PROMPT_NAME)
    else: 
        def embed_meaning(texts):
            return meaning_model.encode(texts, convert_to_numpy=True,
                                        show_progress_bar=False)

        def embed_attribute(texts):
            return attribute_model.encode(texts, convert_to_numpy=True,
                                    show_progress_bar=False)

    return embed_meaning, embed_attribute
