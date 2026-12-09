"""Words of a generation and the top-k alternative continuations of every step.

``generate_words`` groups the generated token ids into words; ``generate_subsequences``
rebuilds, from the stored per-step logits, the ``n`` alternative next tokens of every
step together with their probabilities, decoded texts, entropy and the negative
log-probability of the emitted token (the two baselines the pipeline reports).
"""
import numpy as np
from copy import deepcopy
import torch
import random

SEED = 6400
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True) 

def generate_words(token_ids, tokenizer): 
    """
    Group a flat list of token IDs into words and track which token IDs belong to each word.

    Word boundaries are detected by leading space characters (including unicode variants
    such as ▁ and Ġ) and by punctuation tokens that always start a new segment.

    Args:
        token_ids (list[int]): Ordered list of token IDs from the model output.
        tokenizer: HuggingFace tokenizer used to convert IDs to strings.

    Returns:
        tuple:
            generated_words (list[str]): Decoded surface-form words.
            tokens_ids_across_words (list[list[int]]): For each word, the list of token IDs
                that compose it.
    """
    generated_words = []
    tokens_ids_across_words = []
    tokens_ids_per_word = []
    current_text_tokens = []

    start_new = False

    for token in token_ids:  
        token_text = tokenizer.convert_ids_to_tokens(token, skip_special_tokens = False)
        if token_text.startswith((',', '.', '!', "\"", "?", ";", ":", "(", ")", "`", "´", 
                                  '\u2581(', '</s>', '\u2581\"', '\u2581(', '\u2581\'', "\u2581`", "\u2581´", 
                                  '\u0120(', '<|im_end|>', '\u0120\"', '\u0120(', '\u0120\'', "\u0120`", "\u0120´", 
                                  '<|end|>')): #or token_text in (',', '.', '!', '"', '?', ';', ':', "'", '(', ')', '</s>'):
            if current_text_tokens:
                word = tokenizer.convert_tokens_to_string(current_text_tokens)
                tokens_ids_across_words.append(tokens_ids_per_word)
                generated_words.append(word) 
            start_new = True
            tokens_ids_per_word = [token]
            current_text_tokens = [token_text]
        elif token_text.startswith(' ') or token_text.startswith('\u2581') or token_text.startswith('\u0120') or start_new:
            # Save previous word if it exists
            if current_text_tokens:
                word = tokenizer.convert_tokens_to_string(current_text_tokens)
                tokens_ids_across_words.append(tokens_ids_per_word)
                generated_words.append(word)
            # Start new word
            current_text_tokens = [token_text]
            tokens_ids_per_word = [token]
            start_new = False
        else:
            # Continue building current word
            current_text_tokens.append(token_text)
            tokens_ids_per_word.append(token)
    
    if current_text_tokens:
        word = tokenizer.convert_tokens_to_string(current_text_tokens)
        generated_words.append(word)
        tokens_ids_across_words.append(tokens_ids_per_word)
        
    return generated_words, tokens_ids_across_words

import torch
import torch.nn.functional as F

from utils.step_logits import StepLogits

def top_p_scaling(logits, p=0.9, temperature=1.0):
    """
    Apply temperature scaling followed by top-p (nucleus) filtering to a logits tensor.

    Tokens outside the top-p probability mass are masked to -inf so they receive
    zero probability after softmax. At least one token (the highest-ranked) is
    always retained.

    Args:
        logits (torch.Tensor): 1-D or batched logits tensor of shape (..., vocab_size).
        p (float): Cumulative probability threshold for nucleus filtering. Default 0.9.
        temperature (float): Softmax temperature; values < 1 sharpen, > 1 flatten the
            distribution. Default 1.0.

    Returns:
        torch.Tensor: Filtered logits of the same shape as the input, with out-of-nucleus
            positions set to -inf.
    """
    logits = logits / temperature
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    sorted_indices_to_remove = cumulative_probs > p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = False
    sorted_logits[sorted_indices_to_remove] = float('-inf')
    filtered_logits = torch.zeros_like(logits).scatter_(-1, sorted_indices, sorted_logits)
    
    return filtered_logits
    
def build_step_alternatives(logits, prefix_ids, tokenizer, k, method="top_k",
                           selection_p=0.90, question=None, chosen_id=None,
                           current_seq=None, prev_chosen_probs=None, scaling_p=None):
    """
    Alternative next-token continuations of a *single* generation step.

    This is the per-step body of :func:`generate_subsequences`, factored out so the
    post-hoc pipeline (which replays stored logits) and the on-the-fly abstention
    decoders (which see logits as they are produced) build their alternatives with
    one implementation.

    Three selection strategies are supported:
        - "sampling"  : Multinomial sampling over the full (optionally top-p-scaled) distribution.
        - "top_k"     : Deterministic selection of the k highest-probability tokens.
        - anything else: Nucleus (top-p) selection capped at `max_k=20` tokens.

    Args:
        logits (torch.Tensor | dict): Raw (unprocessed) logits over the vocabulary at
            this step, shape ``(vocab,)``, as the online decoder hands them over -- or
            the compact top-K record a generations file stores in their place (see
            :mod:`utils.step_logits`). A compact record answers ``top_k`` and nucleus
            selection exactly, including the probability of an emitted token that fell
            outside the stored K; it cannot answer ``method='sampling'`` or
            ``scaling_p``, both of which read the whole vocabulary, and raises there.
        prefix_ids (list[int]): Token IDs generated before this step (``prev_seq``).
        tokenizer: HuggingFace tokenizer for decoding token IDs to strings.
        k (int): Number of alternative tokens to sample/select.
        method (str): "sampling", "top_k", or nucleus (any other string). Default "top_k".
        selection_p (float): Nucleus probability threshold for the nucleus method. Default 0.90.
        question (str | None): Prepended when building the question-decoded alternatives.
            ``None`` is treated as the empty string.
        chosen_id (int | None): The token actually emitted at this step, used for
            ``current_prob`` / ``ln_prob``. ``None`` leaves both ``None``.
        current_seq (list[int] | None): ``prefix_ids + [chosen_id]``; derived when not given.
        prev_chosen_probs (list[float] | None): Probabilities of the tokens chosen at the
            *preceding* steps. The cumulative ``alternative_sequence_probs`` multiply
            these in, so a step scored in isolation (``None``) yields the bare token
            probability.
        scaling_p (float | None): If set, top-p-scale the logits before selection.

    Returns:
        dict: One step entry with the keys listed in :func:`generate_subsequences`,
            plus ``alternative_token_ids`` and ``alternative_token_logits`` (the raw
            logits of the selected alternatives, which the online path renormalises
            into its measurement distribution).
    """
    question = '' if question is None else question
    prev_seq = list(prefix_ids)
    if current_seq is None:
        current_seq = prev_seq + ([] if chosen_id is None else [chosen_id])
    else:
        current_seq = list(current_seq)
    current_probs = [] if prev_chosen_probs is None else list(prev_chosen_probs)

    seq_step = list()
    seq_probs = []
    token_probs = []
    s_str = []
    seq_step_decoded = []

    view = StepLogits.from_step(logits, chosen_id=chosen_id)

    if scaling_p is not None:
        if not view.is_full:
            raise ValueError(
                'scaling_p needs the whole vocabulary (top-p scaling renormalises over '
                'it) and this step stores only its top-K logits; drop scaling_p or '
                'rebuild the alternatives from a run generated with full logits.')
        view = StepLogits.from_full(top_p_scaling(view.full_logits(), p=scaling_p,
                                                  temperature=1.0))

    if method == "sampling":
        if not view.is_full:
            raise ValueError(
                "method='sampling' draws from the full vocabulary and this step stores "
                "only its top-K logits; use method='top_k' or the nucleus method, which "
                "a stored prefix answers exactly.")
        probs_og = torch.softmax(view.full_logits(), dim=-1)
        sel_ids = torch.multinomial(probs_og, num_samples=k, replacement=True)
        # Sampling can repeat a token, so the selection is indexed rather than
        # deduplicated: each draw keeps its own full-distribution probability.
        sel_probs = probs_og[sel_ids]
        sel_logits = view.full_logits()[sel_ids]
        # Sampling scores the step by the entropy of the whole distribution it drew
        # from, not of the draw; the selective methods score their selection.
        entropy_probs = probs_og
        current_prob = None if chosen_id is None else float(probs_og[int(chosen_id)])
    else:
        if method == "top_k":
            sel_ids, sel_logits = view.top(k)
        else:
            # Nucleus, capped at max_k=20 as the reference does. The cap is also what
            # keeps this answerable from a stored prefix of K >= 20 alternatives.
            sel_ids, sel_logits = view.top_p_prefix(selection_p, max_k=20)
        sel_probs = torch.softmax(sel_logits, dim=-1)
        entropy_probs = sel_probs
        if chosen_id is None:
            current_prob = None
        else:
            hit = (sel_ids == int(chosen_id)).nonzero()
            # Renormalised over the selection when the emitted token is in it; its
            # true full-vocabulary probability when the step ranked it below the cut.
            current_prob = float(sel_probs[int(hit[0])]) if hit.numel() else None
            if not current_prob:
                current_prob = view.prob(chosen_id)

    alternative_ids = [int(i) for i in sel_ids.tolist()]
    for j, token_id in enumerate(alternative_ids):
        token_str = tokenizer.decode([token_id], skip_special_tokens=False)
        token_prob = float(sel_probs[j])
        if token_prob == 0:
            token_prob = 0.0000001
        tmp_tokens = deepcopy(prev_seq)
        tmp_tokens.extend([token_id])
        seq_step.append(tmp_tokens)
        seq_step_decoded.append(tokenizer.decode(prev_seq + [token_id], skip_special_tokens=False))#(current_seq_decoded + ' ' + token['token_str'])
        tmp = current_probs + [token_prob]
        seq_probs.append(np.prod(tmp))
        s_str.append(token_str)
        token_probs.append(token_prob)

    ln_prob = None if current_prob is None else -np.log(current_prob)
    log_vals = torch.where(
        entropy_probs == 0,
        torch.zeros_like(entropy_probs),
        torch.log(entropy_probs)
    )
    entropy = - torch.sum(entropy_probs * log_vals)

    prev_seq_decoded = tokenizer.decode(prev_seq, skip_special_tokens=True)
    return {'prev_seq': prev_seq,
            'prev_seq_decoded': prev_seq_decoded,
            'prev_seq_question_decoded': question + ' ' + prev_seq_decoded,
            'current_seq': current_seq,
            'current_prob' : current_prob,
            'entropy' : entropy,
            'ln_prob' : ln_prob,
            'alternative_sequence_tokens' : seq_step,
            'alternative_sequence_probs' : seq_probs,
            'alternative_token_probs' : token_probs,
            'alternative_sequence_decoded' : seq_step_decoded,
            'alternative_sequence_question_decoded': [question + ' ' + s for s in seq_step_decoded],
            'alternative_tokens_str' : s_str,
            'alternative_token_ids' : alternative_ids,
            'alternative_token_logits' : [float(v) for v in sel_logits]}


def generate_subsequences(step_sequences, tokenizer, gen_ids, sampling_k = 10, scaling_p = None, selection_p = 0.9, method = "top_k", question = ""):
    """
    For each generation step, sample or select alternative next-token continuations and
    compute their associated probabilities, entropies, and negative log-probabilities.

    A thin loop over :func:`build_step_alternatives`, which holds the per-step logic.

    Three sampling strategies are supported:
        - "sampling"  : Multinomial sampling over the full (optionally top-p-scaled) distribution.
        - "top_k"     : Deterministic selection of the k highest-probability tokens.
        - anything else: Nucleus (top-p) selection capped at `max_k=20` tokens.

    Args:
        step_sequences (list[dict]): One entry per generation step, each holding that
            step's distribution -- either as 'logits' (a full ``(vocab,)`` tensor, the
            historical format) or as the compact top-K record ``generate_with_topk``
            writes today, see :mod:`utils.step_logits`. Both are read transparently;
            only 'sampling' and ``scaling_p`` require the full form. Step ``i``'s
            prefix and committed sequence are sliced from ``gen_ids`` rather than read
            off the step: a per-step copy is n^2 ints over a generation and says
            nothing ``gen_ids`` does not. Records written before that change carry
            'prev_seq'/'current_seq' keys holding exactly these slices; they are
            ignored, not contradicted.
        tokenizer: HuggingFace tokenizer for decoding token IDs to strings.
        gen_ids (list[int]): The actually generated token ID at each step (used to look up
            the current token's probability, and as the source of every step's prefix).
        sampling_k (int): Number of alternative tokens to sample/select per step. Default 10.
        scaling_p (float | None): If set, apply top-p scaling to logits before sampling.
            Default None (no scaling).
        selection_p (float): Nucleus probability threshold used in the nucleus method. Default 0.9.
        method (str): Sampling strategy — "sampling", "top_k", or nucleus (any other string).
            Default "sampling".
        question (str): The prompt/question string prepended when building decoded alternatives.
            Default "".

    Returns:
        list[dict]: One dict per step with keys:
            'prev_seq', 'prev_seq_decoded', 'prev_seq_question_decoded',
            'current_seq', 'current_prob', 'entropy', 'ln_prob',
            'alternative_sequence_tokens', 'alternative_sequence_probs',
            'alternative_token_probs', 'alternative_sequence_decoded',
            'alternative_sequence_question_decoded', 'alternative_tokens_str',
            'alternative_token_ids', 'alternative_token_logits'.
    """
    seq_tokens = []
    current_probs = []
    for i, items in enumerate(step_sequences):
        step = build_step_alternatives(
            logits=items, prefix_ids=gen_ids[:i], tokenizer=tokenizer,
            k=sampling_k, method=method, selection_p=selection_p, question=question,
            chosen_id=gen_ids[i], current_seq=gen_ids[:i + 1],
            prev_chosen_probs=current_probs, scaling_p=scaling_p)
        current_probs.append(step['current_prob'])
        seq_tokens.append(step)

    return seq_tokens
