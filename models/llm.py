"""The generating LLM: loading, chat templating, one ``model.generate`` call
(``predict``) and the stage-1 sampling run with per-step top-k logits
(``generate_with_topk``). The decoding strategies live in ``decoding.strategies``."""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor, AutoModelForMultimodalLM
import logging

from utils.step_logits import DEFAULT_TOP_K, compact_logits


def find_newline_token_ids(tokenizer):
    """Every vocabulary id whose token contains a newline.

    Treating these as additional EOS ids makes a QA answer stop at the end of its
    line instead of running on into a new "Question:" block.
    """
    newline_token = tokenizer.convert_ids_to_tokens(tokenizer.encode("\n"))[-1]
    newline_token_ids = []
    for token, token_id in tokenizer.get_vocab().items():
        if newline_token in token:
            newline_token_ids.append(token_id)
    return newline_token_ids


def valid_len(seqs, eos_ids):
    """Usable length of each generated sequence: up to and including the first EOS.

    Args:
        seqs (torch.Tensor): (N, L) generated token ids, prompt already removed.
        eos_ids (torch.Tensor): (n_eos,) every id that terminates a sequence.

    Returns:
        torch.Tensor: (N,) length of each sequence, ``L`` where no EOS occurs.
    """
    eos_mask = torch.isin(seqs, eos_ids)
    first_eos_pos = eos_mask.float().argmax(dim=1)
    has_eos = eos_mask.any(dim=1)
    full_len = torch.full_like(first_eos_pos, seqs.size(1))
    return torch.where(has_eos, first_eos_pos + 1, full_len)


class LLM():
    """
    Wrapper around a local HuggingFace causal LM (Mistral, Qwen, Llama, Phi, gpt-oss
    and Gemma families), with the chat templating each family expects.
    """
    def __init__(self, model_id = 'mistralai/Mistral-7B-Instruct-v0.3'):
        """
        Loads the model weights locally via HuggingFace transformers.

        Parameters
        ----------
        model_id : str
            Model identifier; its family (mistral, qwen, llama, phi, oss, gemma) decides
            the architecture-specific loading path.
        """
        self.model_id = model_id
        if 'mistral' in model_id.lower():
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)

            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                device_map="auto",           # send layers to GPU if VRAM allows
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True
            )

        if 'oss' in model_id.lower():
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.model = AutoModelForCausalLM.from_pretrained(
                "openai/gpt-oss-20b",
                device_map="auto",
                torch_dtype="auto",
            )

        if 'qwen' in model_id.lower():
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                device_map="auto",
                torch_dtype=torch.float16,
            )

        if 'llama' in model_id.lower():
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                device_map="auto",
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True
            )

        if 'gemma' in model_id.lower():
            self.processor = AutoProcessor.from_pretrained(model_id)

            self.model = AutoModelForMultimodalLM.from_pretrained(
                model_id,
                device_map="auto",
                torch_dtype=torch.bfloat16,
            )

            # The rest of the code expects self.tokenizer.
            self.tokenizer = self.processor.tokenizer

        elif 'phi' in model_id.lower():
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                device_map="auto",
                torch_dtype=torch.float16,
                trust_remote_code=True,
                attn_implementation="eager"
            )

    def predict(self, prompt, temperature = 0.9, return_all = False, **gen_kwargs):
        """
        Runs one ``model.generate`` call on a single prompt.

        Parameters
        ----------
        prompt : str
            The user prompt to send to the model.
        temperature : float, optional
            Sampling temperature. Higher values increase randomness. Default is 0.9.
        return_all : bool, optional
            If True, also returns the raw token IDs and the full generation output
            object alongside the decoded text. Default is False.
        **gen_kwargs
            Extra arguments forwarded to ``model.generate``, e.g.
            ``eos_token_id`` (see :func:`find_newline_token_ids`) or
            ``max_new_tokens``. Later keys win over the defaults set here.

        Returns
        -------
        str
            The generated text response.
        tuple (str, list, GenerateOutput), optional
            If return_all=True: (generated_text, gen_ids, full_output).
        """
        if 'mistral' in self.model_id.lower(): 
            chat = [
                {"role": "user", "content": prompt}
            ]
            
            encoded = self.tokenizer.apply_chat_template(
                chat,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True
            ).to(self.model.device)

            # Set pad_token_id if needed
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

            with torch.no_grad():
                out = self.model.generate(
                    **encoded,  # Unpacks input_ids and attention_mask
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.9,
                    return_dict_in_generate=True,
                    output_scores=False, 
                    output_logits=True, 
                    pad_token_id=self.tokenizer.pad_token_id,
                    max_new_tokens=1024,
                    **gen_kwargs
                )

            prompt_length = encoded['input_ids'].shape[1]
            
            full_seq = out.sequences[0] 
            gen_ids = full_seq[prompt_length:].tolist()
            generated_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            if return_all: 
                return generated_text, gen_ids, out
            else: return generated_text

        if "gemma" in self.model_id.lower(): 
            chat = [
                {"role": "user", "content": prompt}
            ]

            text = self.processor.apply_chat_template(
                chat,
                tokenize=False,
                add_generation_prompt=True,
            )

            encoded = self.processor(
                text=text,
                return_tensors="pt",
            ).to(self.model.device)

            with torch.no_grad():
                out = self.model.generate(
                    **encoded,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.95,
                    #top_k=64,
                    return_dict_in_generate=True,
                    output_scores=False,
                    output_logits=True,
                    max_new_tokens=1024,
                    **gen_kwargs
                )

            prompt_length = encoded["input_ids"].shape[1]
            gen_ids = out.sequences[0, prompt_length:].tolist()

            generated_text = self.processor.decode(
                gen_ids,
                skip_special_tokens=True
            )
            
            if return_all:
                return generated_text, gen_ids, out
            else:
                return generated_text
        
        if 'qwen' in self.model_id.lower(): 
            chat = [
                {"role": "user", "content": prompt}
            ]
            
            text = self.tokenizer.apply_chat_template(
                chat,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            )
            encoded = self.tokenizer(
                [text],
                return_tensors="pt",
                #return_dict=True
            ).to(self.model.device)

            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

            with torch.no_grad():
                out = self.model.generate(
                    **encoded,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.8,         # recommended for non-thinking mode
                    top_k=20,          # recommended for non-thinking mode
                    return_dict_in_generate=True,
                    output_scores=False,
                    output_logits=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    **gen_kwargs
                )

            prompt_length = encoded['input_ids'].shape[1]
            full_seq = out.sequences[0]
            gen_ids = full_seq[prompt_length:].tolist()
            generated_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)

            if return_all:
                return generated_text, gen_ids, out
            else:
                return generated_text

        if 'llama' in self.model_id.lower():
            chat = [
                {"role": "user", "content": prompt}
            ]

            text = self.tokenizer.apply_chat_template(
                chat,
                tokenize=False,
                add_generation_prompt=True
            )
            encoded = self.tokenizer(
                [text],
                return_tensors="pt"
            ).to(self.model.device)

            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

            with torch.no_grad():
                out = self.model.generate(
                    **encoded,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.9,
                    return_dict_in_generate=True,
                    output_scores=False,
                    output_logits=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    max_new_tokens=1024,
                    **gen_kwargs
                )

            prompt_length = encoded['input_ids'].shape[1]
            full_seq = out.sequences[0]
            gen_ids = full_seq[prompt_length:].tolist()
            generated_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)

            if return_all:
                return generated_text, gen_ids, out
            else:
                return generated_text
            
        if 'phi' in self.model_id.lower():
            chat = [
                {"role": "system", "content": "You are a helpful AI assistant."},
                {"role": "user", "content": prompt}
            ]
            
            text = self.tokenizer.apply_chat_template(
                chat,
                tokenize=False,
                add_generation_prompt=True
            )
            encoded = self.tokenizer(
                [text],
                return_tensors="pt"
            ).to(self.model.device)

            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

            with torch.no_grad():
                out = self.model.generate(
                    **encoded,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.9,
                    return_dict_in_generate=True,
                    output_scores=False,
                    output_logits=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    **gen_kwargs
                )

            prompt_length = encoded['input_ids'].shape[1]
            full_seq = out.sequences[0]
            gen_ids = full_seq[prompt_length:].tolist()
            generated_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)

            if return_all:
                return generated_text, gen_ids, out
            else:
                return generated_text
   
    def eos_token_ids(self, stop_at_newline=False):
        """Ids that terminate a generation, optionally including every newline token.

        Besides the tokenizer's EOS this includes the model's generation_config EOS ids: passing
        ``eos_token_id`` to ``generate`` replaces that list, and for Gemma the tokenizer EOS is
        ``<eos>`` while the end of turn ``<turn|>`` lives only in the generation_config -- without
        it answers run past the turn into a repeated answer up to ``max_new_tokens``.
        """
        ids = [self.tokenizer.eos_token_id]
        config = getattr(getattr(self, 'model', None), 'generation_config', None)
        config_eos = getattr(config, 'eos_token_id', None)
        if config_eos is not None:
            ids += list(config_eos) if isinstance(config_eos, (list, tuple)) else [config_eos]
        if stop_at_newline:
            ids += find_newline_token_ids(self.tokenizer)
        return sorted({i for i in ids if i is not None})

    def generate_with_topk(self, prompt: str, temperature: float = 0.7,
                           stop_at_newline: bool = False, max_new_tokens: int = None,
                           top_k: int = DEFAULT_TOP_K, on_full_logits=None):
        """
        Generates text and returns per-step logit information for all generated tokens.

        Parameters
        ----------
        prompt : str
            Input prompt for generation.
        temperature : float, optional
            Sampling temperature. Default is 0.7.
        stop_at_newline : bool, optional
            Treat every newline-containing token as an additional EOS, as the
            token-clustering reference generator does, so a short-answer QA
            generation ends with its line instead of continuing into another
            question. Default False (unchanged behaviour).
        max_new_tokens : int, optional
            Cap on generated tokens; passed straight to ``model.generate``.
        top_k : int, optional
            Alternatives kept per step. The full ``(vocab,)`` logit vector is
            *not* stored -- at a 150k vocabulary it is ~600 KB per step and the
            pipeline reads a few dozen entries of it -- so each step keeps its
            top-``top_k`` logits plus the normaliser that makes them exact
            full-vocabulary probabilities again (:mod:`utils.step_logits`).
            Default :data:`~utils.step_logits.DEFAULT_TOP_K`.
        on_full_logits : callable, optional
            ``f(logits, gen_ids)`` called once with the trimmed ``(n_steps,
            vocab)`` float32 CPU logits before they are discarded -- the only
            place a metric needing the *whole* vocabulary can see it. Anything it
            computes it must keep itself; the return value is ignored.

        Returns
        -------
        generated_text : str
            Full decoded generated text (including special tokens).
        step_samples : list of dict
            Per-step data, each containing:
            - 'top_ids' / 'top_logits': the step's ``top_k`` most probable token
              ids and their raw logits, descending.
            - 'logZ': ``logsumexp`` over the whole vocabulary, so
              ``logit - logZ`` recovers any kept token's exact log-probability.
            - 'chosen_logit': raw logit of the emitted token, kept even when the
              step ranked it below ``top_k``.
            - 'vocab_size': width of the distribution these came from.
            Step t's prefix and committed sequence are ``gen_ids[:t]`` and
            ``gen_ids[:t + 1]``; they are not copied per step.
        gen_ids : list of int
            Token IDs of the generated sequence.
        gen_ids_decoded : list of str
            Human-readable token strings corresponding to gen_ids.

        Notes
        -----
        Everything after the first EOS is dropped from both ``gen_ids`` and
        ``step_samples`` (the reference's ``_valid_len``), so the recorded steps
        are exactly the usable answer -- downstream metrics never score padding.

        ``generate_subsequences`` reads these records wherever it read the full
        logits, and reproduces the ``top_k`` and nucleus selections exactly. What
        the reduction does cost is anything that reads the whole vocabulary at
        analysis time (``method='sampling'``, ``scaling_p``), which is why
        ``on_full_logits`` exists.
        """
        gen_kwargs = {}
        eos_ids = self.eos_token_ids(stop_at_newline)
        if stop_at_newline:
            gen_kwargs['eos_token_id'] = eos_ids
        if max_new_tokens is not None:
            gen_kwargs['max_new_tokens'] = max_new_tokens

        generated_text, gen_ids, out = self.predict(prompt=prompt, temperature=temperature,
                                                    return_all=True, **gen_kwargs)

        # Trim at the first EOS: generate() pads sequences in a batch and can emit
        # tokens past the terminator, which would otherwise become scored steps.
        if gen_ids and eos_ids:
            n_valid = int(valid_len(torch.tensor([gen_ids]), torch.tensor(eos_ids))[0])
        else:
            n_valid = len(gen_ids)
        gen_ids = gen_ids[:n_valid]

        # Materialized only for a hook that asked for it: at a 150k vocabulary this
        # block is ~600 KB per step, which is the whole reason the records below are
        # reductions rather than copies.
        if on_full_logits is not None and n_valid:
            full_logits = torch.stack([s[0].detach().float().cpu()
                                       for s in out.logits[:n_valid]], dim=0)
            on_full_logits(full_logits, gen_ids)
            del full_logits

        # No prefix fields here either, for the reason decoding.strategies gives:
        # step t's committed sequence is gen_ids[:t + 1] and its prefix gen_ids[:t],
        # both sliced from the gen_ids stored once per record. A copy per step is n^2
        # ints over a generation, which with the logits reduced to a top-K slice is
        # now the larger of the two (2.70 MB against 1.59 MB at 1024 steps).
        step_samples = [compact_logits(step_scores[0], chosen_id=gen_ids[step_idx],
                                       top_k=top_k)
                        for step_idx, step_scores in enumerate(out.logits[:n_valid])]

        gen_ids_decoded = self.tokenizer.convert_ids_to_tokens(gen_ids)
        
        generated_text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
        return generated_text, step_samples, gen_ids, gen_ids_decoded


    def _encode_chat(self, prompt: str):
        model_id = self.model_id.lower()

        if 'phi' in model_id:
            chat = [
                {"role": "system", "content": "You are a helpful AI assistant."},
                {"role": "user", "content": prompt}
            ]
        else:
            chat = [{"role": "user", "content": prompt}]

        if 'qwen' in model_id:
            text = self.tokenizer.apply_chat_template(
                chat,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            )
            return self.tokenizer(
                [text],
                return_tensors="pt"
            ).to(self.model.device)

        elif 'gemma' in model_id:
            text = self.processor.apply_chat_template(
                chat,
                tokenize=False,
                add_generation_prompt=True
            )
            return self.processor(
                text=text,
                return_tensors="pt"
            ).to(self.model.device)

        else:
            text = self.tokenizer.apply_chat_template(
                chat,
                tokenize=False,
                add_generation_prompt=True
            )
            return self.tokenizer(
                [text],
                return_tensors="pt"
            ).to(self.model.device)
