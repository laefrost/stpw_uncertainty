# Attribute-conditional uncertainty and decoding for LLMs

Laetitia S. Frost, Eyke Hüllermeier, Alireza Javanmardi

| **[Abstract](#abstract)**
| **[Citation](#citation)**
| **[Requirements](#requirements)**
| **[Installation](#installation)**
| **[Tutorial](#tutorial)**
| **[Codebase](#codebase)**

[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6+-red.svg)](https://pytorch.org/get-started/locally/)
[![License](https://img.shields.io/badge/License-TODO-blue.svg)](LICENSE)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-green.svg)](https://github.com/laefrost/stpw_uncertainty/graphs/commit-activity)

## Abstract

Semantic uncertainty of large language models (LLMs), i.e., their lack of confidence in the meaning of the generated output, is a well-established indicator of the reliability of short responses. However, in long-form generation, a single response-level estimate cannot distinguish reliable from unreliable units of meaning. Thus, we propose to represent and quantify the semantic uncertainty stepwise, i.e., induced by the next-token distribution at each step during generation, without additional post hoc response decomposition or access to internal model states that existing approaches rely on. We introduce the concept of an attribute as the topic a unit of meaning refers to, which can be identified as soon as it emerges. By representing the alternative tokens at each step jointly by both their meaning and attribute, we can separate uncertainty due to variation across attributes from uncertainty due to contradictory meanings within attributes. Given that the latter primarily indicates potential factual errors, we leverage our representation to construct an attribute-conditional, kernel-based von Neumann entropy that specifically quantifies this kind of uncertainty. Empirically, we show this is more predictive of token- and unit-wise accuracy in long-form language generation than existing baselines. Since our representation is available before a token is committed, we further utilize it to steer decoding and improve the factual correctness of generated responses.

## Citation

```
@misc{TODO,
      title={TODO},
      author={TODO},
      year={TODO},
      eprint={TODO},
      archivePrefix={arXiv},
      primaryClass={TODO},
      url={https://arxiv.org/abs/TODO},
}
```

## Requirements

### Hardware Dependencies

The generating LLM is loaded with `device_map="auto"` in half precision (float16 or
bfloat16, depending on the model family), so a CUDA GPU that holds the model is
expected. `models/llm.py` has loading paths for the Mistral, Qwen, Llama, Phi, gpt-oss
and Gemma families; the examples below use `mistralai/Mistral-7B-Instruct-v0.3`.

The sentence encoders and the NLI model run on the GPU when one is available and take
half precision with `--emb_fp16` / `--nli_fp16`.

### Software Dependencies

Dependencies for this code include Python >= 3.10 (developed on 3.14) and PyTorch >= 2.6.

In `requirements.txt`, we list the minimum versions for all Python packages.

## Installation

Install the PyTorch build matching your CUDA toolkit first
([https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)),
then the remaining dependencies at the root folder of this repository:

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt_tab'); nltk.download('stopwords')"
python -m spacy download en_core_web_sm   # generate_nli_pairs.py and the LongFact topic field
```

`utils/subsequences.py` switches on `torch.use_deterministic_algorithms(True)` at
import, so on CUDA set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before running anything.

Our experiments rely on Hugging Face for all models and for TriviaQA, which are
downloaded upon first execution. For gated models such as Mistral, request access on
the model's Hugging Face page and log in with `hf auth login` (or set the environment
variable `HF_TOKEN`). The LongFact prompts are downloaded from the
[long-form-factuality](https://github.com/google-deepmind/long-form-factuality)
repository upon first execution, and the FactScore biography entities ship with this
repository in `data/prompt_entities.txt`.

## Tutorial

Every file a run reads or writes is named `<exp_name>_<dataset>_<...>.pkl`, so a
directory prefix on `--exp_name` moves them together. The options of all three scripts
come from one parser (`utils/utils.py`); each script reads the ones it needs.

Stage 2 and the decoders take a meaning encoder and an attribute encoder. Any
SentenceTransformer id or directory works; *Finetuning the encoders* describes how
the two used here are trained.

### Stage 1: Sampling Answers

One answer per prompt at temperature 0.1, every step's top-`k`
logits stored (`--store_top_k`, default 100):

```bash
python generate_answers.py --model_id mistralai/Mistral-7B-Instruct-v0.3 \
    --dataset factscore_bio --task_type bio --num_samples 200 --exp_name runs/mistral
# -> runs/mistral_factscore_bio_generations.pkl
```

### Stage 2: Scoring Uncertainty

Score the generations with the meaning encoder, the attribute
encoder and the NLI model:

```bash
python compute_uncertainty.py --model_id mistralai/Mistral-7B-Instruct-v0.3 \
    --dataset factscore_bio --task_type bio --exp_name runs/mistral --n 10 \
    --emb_model_id <meaning encoder> --emb_model_id_deltas <attribute encoder> \
    --ellm_model_id microsoft/deberta-large-mnli --se_transitive_closure --emb_fp16 --nli_fp16
# -> runs/mistral_factscore_bio_uqs.pkl, _nli_clusters.pkl, _timings.csv
```

`--model_id` must be the model that produced the generations (its tokenizer rebuilds
the alternatives). `--task_type bio` embeds the question plus the last sentence of each
alternative; `qa` embeds the question plus the whole decoded alternative. The VNE grid
is set by `--vne_grid_gammas`, `--vne_grid_attribute_gammas` and `--vne_grid_targeted`
(see *Metric grid*); `--use_uniform` weights the alternatives uniformly inside the VNE
estimators and writes `_uqs_uniform.pkl`; `--reuse_nli_clusters` reloads SE's classes
(and the NLI baselines' relations) from the cache instead of running the NLI model
again; `--limit N` scores the first `N` generations. `--baselines` and
`--emb_baselines` add the published estimators (*Baselines*), and `--function_masking`
gives SE and the baselines the function-word treatment of the method
(*Function words in every method*).

### Decoding

One answer per prompt under a decoding strategy:

```bash
python decode_answers.py --model_id mistralai/Mistral-7B-Instruct-v0.3 \
    --dataset factscore_bio --task_type bio --num_samples 200 --exp_name runs/mistral \
    --emb_model_id <meaning encoder> --emb_model_id_deltas <attribute encoder> \
    --decoding_strategy mbr --top_n 20
# -> runs/mistral_factscore_bio_mbr_generations.pkl
```

`--decoding_strategy` is one of `mbr`, `mbr_original`, `mbr_attr`, `cond_beam`,
`cond_beam_attr`, `sem_beam`, `greedy`, `sampling`, `beam`, `dola`, `contrastive`;
`python decode_answers.py --help` documents every strategy's options.

## Codebase

### Repository Structure

The repository has three parts:

* **Post-hoc uncertainty** (`compute_uncertainty.py`): for every step of a stored
  generation, the top-`n` alternative next tokens are embedded twice and the
  probability-weighted kernel von Neumann entropies give `H(M)`, `H(C)`, `H(M, C)` and
  the attribute-conditional entropy `H(M | C) = H(M, C) - H(C)`. The same four quantities
  are computed by semantic entropy (SE) over NLI-derived meaning and attribute classes, and
  the two token-level baselines (entropy of the step's distribution, negative
  log-probability of the emitted token) are stored alongside. On request it also scores
  four published estimators adapted to the generation step -- Claim-Conditioned
  Probability, Semantic Density, Kernel Language Entropy and TokenSAR -- with the model
  behind each of them an option, so they can be run on the same NLI model or the same
  sentence encoders as the method (*Baselines*).
* **Decoding** (`decode_answers.py`): attribute-conditional Bayes-optimal (MBR) decoding
  and its attribute-aware variant, attribute-conditional beam search, a semantically
  steered beam search, and the baselines greedy / sampling / beam / DoLa / contrastive
  search, all writing the same record format.
* **Encoder finetuning** (`generate_nli_pairs.py`, `finetune_embedding.py`): the
  NLI-labelled prefix pairs and the training runs that turn a sentence encoder into the
  attribute encoder, the meaning encoder, or one two-view encoder carrying both.

```
generate_answers.py       stage 1: sample one answer per prompt, store per-step top-k logits
decode_answers.py         stage 1': decode with one of the decoding strategies
compute_uncertainty.py    stage 2: score a generations file (VNE, SE, entropy, NLL, baselines)
generate.sh / uq.sh / decode.sh   drivers for the three scripts with the reported settings as defaults
generate_nli_pairs.py     stage 0: NLI-labelled prefix pairs for encoder finetuning
finetune_embedding.py     stage 0': finetune the attribute / meaning / two-view encoders on them

models/
  llm.py                  the generating LLM: loading, chat template, generate_with_topk
  nli.py                  the NLI model behind semantic entropy and the NLI baselines
  embedders.py            sentence-transformer loading and batched encoding (shared)
  pooling.py              last-content-token pooling head (finetuning option)
utils/
  utils.py                pickle I/O, logging, the shared argument parser, prompt template
  data.py                 prompt sets: TriviaQA, FactScore biographies, LongFact
  subsequences.py         words of a generation; top-n alternatives of every step
  step_logits.py          the compact per-step logit record and its reader
  token_types.py          number / function-word / punctuation / name masks of a step
  nested_views.py         attribute and meaning blocks of a two-view encoder
  peft_adapters.py        LoRA adapter check for finetuned encoders
  precision.py            half precision for the encoders (bf16 for Gemma)
  timing.py               per-stage timing
  nli_lexicon.py          WordNet synonyms / antonyms / siblings and the sentence sources
uncertainty/
  vne.py                  masked kernels and the von Neumann entropies
  metric_specs.py         the VNE configuration grid and the record keys
  se.py                   semantic entropy and the NLI meaning / attribute classes
  semantic_classes.py     greedy class construction over NLI relations
  nli_texts.py            the texts the NLI model compares
  ccp.py                  baseline: Claim-Conditioned Probability
  semantic_density.py     baseline: Semantic Density
  kernel_language_entropy.py  baseline: Kernel Language Entropy
  token_sar.py            baseline: TokenSAR and its similarity model
  function_masking.py     the function-word mask for SE and the baselines
  embedding_baselines.py  CCP / Semantic Density / KLE over the encoders' kernels
decoding/
  mbr_decoding.py         Bayes risks, H(M | C) of a live step, branch sets, kernel masks
  strategies.py           DecodingLLM: the decoding loops behind every strategy
finetuning/
  data.py                 the pair file format, kernel-task label remaps, prefix-grouped split
  losses.py               the two-view (Matryoshka) cosine loss and the label -> target map
  evaluators.py           margin evaluators that select the checkpoints
data/prompt_entities.txt  the FactScore biography entities
```

### Reproducing the Experiments

The scores reported in the paper are the VNE config with the meaning kernel
RBF(γ = 1), the attribute kernel RBF(γ = 7) and the function-word mode `low`,
i.e. the `metrics_results` entry whose key is

```
name: vne_attribute_info: embedding_gamma: 1_combination: soft_gamma_diff_meaning: None_gamma_diff_attribute: None_targeted: low_gamma_attribute: 7
```

(stage name `vne_rbf1_attribute-rbf7_soft_targeted-low_embedding`), and the decoders with the
same two kernels. The three drivers have these settings as defaults; each takes its
settings from environment variables and forwards anything on its command line to the
python script.

```bash
# 1. sample the answers (one per prompt, top-100 logits per step)
MODEL_ID=mistralai/Mistral-7B-Instruct-v0.3 DATASET=factscore_bio TASK_TYPE=bio \
    EXP_NAME=runs/mistral NUM_SAMPLES=200 ./generate.sh
# = python generate_answers.py --model_id mistralai/Mistral-7B-Instruct-v0.3 --dataset factscore_bio \
#       --task_type bio --exp_name runs/mistral --num_samples 200 --store_top_k 100

# 2. score them: meaning gamma 1, attribute gamma 7, function words 'low', n = 10 alternatives
EMB_MEANING=<meaning encoder> EMB_ATTRIBUTE=<attribute encoder> \
    MODEL_ID=mistralai/Mistral-7B-Instruct-v0.3 DATASET=factscore_bio TASK_TYPE=bio \
    EXP_NAME=runs/mistral ./uq.sh
# = python compute_uncertainty.py --model_id mistralai/Mistral-7B-Instruct-v0.3 --dataset factscore_bio \
#       --task_type bio --exp_name runs/mistral --n 10 \
#       --emb_model_id <meaning encoder> --emb_model_id_deltas <attribute encoder> \
#       --ellm_model_id microsoft/deberta-large-mnli --se_transitive_closure \
#       --vne_grid_gammas 1 --vne_grid_attribute_gammas 7 \
#       --emb_fp16 --nli_fp16 --emb_batch_size 512 --nli_batch_size 256
#       --baselines all
# -> runs/mistral_factscore_bio_uqs.pkl; metrics_results holds SE, the reported config
#    and its type_gate / name_mask variants; ccp / semantic_density / kle / token_sar
#    hold the baselines
# FUNCTION_MASKING=low ./uq.sh (= --function_masking low) masks the function words in
# SE and the baselines as well -> runs/mistral_factscore_bio_uqs_fw-low.pkl;
# FUNCTION_MASKING="none low" scores every method both ways -> ..._uqs_fw-none-low.pkl

# 3. decode with the same kernels: K_M = RBF(1), K_C = RBF(7), top-20 alternatives per step
EMB_MEANING=<meaning encoder> EMB_ATTRIBUTE=<attribute encoder> \
    MODEL_ID=mistralai/Mistral-7B-Instruct-v0.3 DATASET=factscore_bio TASK_TYPE=bio \
    EXP_NAME=runs/mistral STRATEGIES="mbr mbr_attr cond_beam greedy beam" ./decode.sh
# = python decode_answers.py --model_id mistralai/Mistral-7B-Instruct-v0.3 --dataset factscore_bio \
#       --task_type bio --exp_name runs/mistral --num_samples 200 --top_n 20 \
#       --emb_model_id <meaning encoder> --emb_model_id_deltas <attribute encoder> \
#       --decoding_strategy mbr --mbr_gamma 1 --mbr_gamma_attribute 7          (per strategy)
# -> runs/mistral_factscore_bio_<strategy>_generations.pkl
```

`--vne_grid_gammas` / `--vne_grid_attribute_gammas` take comma-separated lists, so
`GAMMAS=0.1,1,5 ATTRIBUTE_GAMMAS=1,7 ./uq.sh` scores every (meaning, attribute) pair in one
run; a pair with equal widths is stored without the `gamma_attribute` key. `BASELINES`
(default `all`) and `EMB_BASELINES` (default `none`) are the driver's `--baselines` /
`--emb_baselines`; `BASELINES=none ./uq.sh` scores the method and SE alone. For the decoders
`KERNEL_MASKS=low` (optionally with `KERNEL_TYPE_GATE=cross-low`,
`KERNEL_NAME_MASK=hard`) applies the post-hoc token-type masks to K_M and K_C; the
baselines `greedy`, `sampling`, `beam`, `dola` and `contrastive` ignore the kernels.
The LongFact runs use `DATASET=longfact_objects` with the same settings.

### Generation files (the input of `compute_uncertainty.py`)

`<exp_name>_<dataset>_generations.pkl` is a pickled `list` with one `dict` per prompt,
exactly as `generate_answers.py` writes it:

```python
{
  'example': {                     # the prompt set entry (utils/data.py)
      'question': str,             #   the question; prepended to every encoded alternative
      'answer':   any,             #   gold answer(s) for QA, None for bio / LongFact
      'topic':    str | None,      #   the entity / concept the prompt is about (optional)
      ...},                        #   other dataset fields (e.g. 'category') are ignored
  'topic':          str | None,    # copy of example['topic']
  'generated_text': str,           # the decoded answer, special tokens included
  'step_sequences': list,          # L per-step logit records (below), step i produced gen_ids[i]
  'gen_ids':        list[int],     # the L generated token ids (the EOS included if one was generated)
  'gen_tokens':     list[str],     # the L token strings (tokenizer.convert_ids_to_tokens)
  'gen_words':      list[str],     # the answer split into words (utils.subsequences.generate_words)
  'gen_ids_words':  list[list[int]] # the token ids composing each word
}
```

A step record holds the model's distribution at that step, reduced to its top-`k`
(`utils/step_logits.py`):

```python
{'top_ids':      torch.IntTensor (k,),    # the k highest-scoring token ids, descending logit
 'top_logits':   torch.FloatTensor (k,),  # their raw logits
 'logZ':         float,                   # logsumexp over the whole vocabulary
 'chosen_logit': float,                   # raw logit of the emitted token (also when it ranks below k)
 'vocab_size':   int}                     # width of the distribution
```

`logit - logZ` is the exact full-vocabulary log-probability of any stored token, so
the top-`n` selection (`--n <= k`), the emitted token's probability and the step's
entropy are recovered exactly. Step `i`'s prefix is `gen_ids[:i]`; nothing else is
stored per step. A record may instead carry a full logit vector, `{'logits': tensor}`
or a bare `(vocab,)` tensor, which the same reader accepts.

`compute_uncertainty.py` reads `example['question']`, `example['answer']`,
`generated_text`, `step_sequences`, `gen_ids`, `gen_tokens` and `gen_words`; every
other key is ignored.

#### Decoding records

`decode_answers.py` writes `<exp_name>_<dataset>_<strategy>_generations.pkl` in the
same outer format (`example`, `topic`, `generated_text`, `gen_ids`, `gen_tokens`,
`gen_words`, `gen_ids_words`), plus the run's settings (`decoding_strategy`,
`mbr_gamma`, `mbr_gamma_attribute`, `kernel_masks`, `num_beams`, the `cond_beam_*`,
`sem_beam_*`, `dola_*` and `contrastive_*` options), the per-token uncertainty
trajectory of the emitted answer (`risks`, `mean_risk`, `max_risk`) and, for the beam
strategies, `beam_stats`. Its `step_sequences` are the decoder's own per-step records
-- `probs` (the top-N view eta), `risk`, `chosen_idx`, `chosen_id` and the strategy's
extra fields, with the candidate ids / texts / per-alternative risks under
`--keep_alternatives` -- rather than logit records. The baselines record no steps
unless `--record_risk` or `--keep_alternatives` asks for a replay pass.

### Output files

`<exp_name>_<dataset>_uqs.pkl` (`_uqs_uniform.pkl` under `--use_uniform`, then
`_fw-low` / `_fw-none-low` under `--function_masking low` / `none low`) is a pickled
`list` aligned with the input:

```python
{
  'question': str, 'true_answer': any,           # from example
  'gen_text': str, 'gen_tokens': [...], 'gen_words': [...],   # passed through
  'metrics_results': [                           # one entry per metric config, SE first
      {'metric':              str,               #   record key of the config (below)
       'entropies_meaning':   [L floats],        #   H(M)     per generated token
       'entropies_attribute': [L floats],        #   H(C)
       'entropies_cond':      [L floats],        #   H(M | C) = joint - attribute  (SE: meaning - attribute)
       'entropies_joint':     [L floats]}        #   H(M, C)                       (SE: = meaning)
  ],
  'ln_probs_token':  [L floats],                 # baseline: -log p of the emitted token
  'entropies_token': [L floats],                 # baseline: entropy of the step's top-n distribution
  # --baselines; None for a baseline that was not asked for
  'ccp':              [L floats],                # CCP, a confidence: higher = more certain
  'semantic_density': [L floats],                # Semantic Density, a confidence
  'kle':              [L floats],                # Kernel Language Entropy, in [0, 1]
  'token_sar':        [L floats],                # TokenSAR, -log p weighted by the token's relevance
  'token_sar_relevance': [...], 'token_sar_similarity': [...],   # TokenSAR's relevance term
  'ccp_relations': [...], 'semantic_density_relations': [...],   # the NLI relations they read
  # --function_masking; the keys above and SE hold the first mode of the run
  'function_masking': None | 'low',              # that mode (None = as published)
  'function_masking_modes': ['none', 'low'],     # every mode of the run
  'function_masked': {'low': {'ccp': [...], 'semantic_density': [...], 'kle': [...],
                              'token_sar': [...], ...}},   # the other modes; None for one mode
  # --emb_baselines; None when off
  'embedding_baselines': {'kle_rbf1_targeted-low_embedding': [L floats], ...},
  'embedding_baseline_config': {...},            # kernels, function-word mode, the two CCP cuts
  'seq_tokens':      [L dicts],                  # the alternatives of every step (below)
  'clusters_nli':    [{'topic_ids':   [n ints]}],   # SE attribute class per alternative, per step
  'meaning_nli':     [{'cluster_ids': [n ints]}]    # SE meaning class per alternative, per step
}
```

Entry `i` of every list scores the step that produced `gen_ids[i]`. VNE entropies are
divided by `log n` and lie in `[0, 1]`. A `seq_tokens` entry
(`utils.subsequences.build_step_alternatives`) carries the step's `n` alternatives:
`alternative_token_ids`, `alternative_tokens_str`, `alternative_token_probs`
(renormalised over the `n`), `alternative_sequence_decoded` (prefix + alternative),
`alternative_sequence_question_decoded`, `current_seq`, `current_prob`, `entropy`,
`ln_prob` and the decoded prefix.

`<exp_name>_<dataset>_nli_clusters.pkl` caches SE's classes and the NLI baselines'
relations per generation (`--reuse_nli_clusters` reads it; relations it lacks are derived
and added), `<exp_name>_<dataset>_timings.csv` the per-stage timings.

### Method

**Alternatives.** At step `i` the `n` most probable next tokens under the stored
distribution are the alternatives `x_1..x_n`, with probabilities `p` renormalised over
the `n` (`utils/subsequences.py`).

**Encoded text.** Each alternative is `decode(gen_ids[:i] + [x_j])`; under
`--task_type bio` its last sentence (`nltk.sent_tokenize`) is taken. The question is
prepended. The meaning encoder (`--emb_model_id`) and the attribute encoder
(`--emb_model_id_deltas`) embed the same texts; a two-view encoder (a checkpoint whose
path contains `tune` and `nested` / `disjoint`) carries both views in one embedding
(`utils/nested_views.py`).

**Entropy.** For a kernel matrix `K` over the alternatives,

```
H(K) = - sum_i lambda_i log lambda_i / log n,   lambda = eigenvalues of diag(sqrt p) K diag(sqrt p)
```

The meaning kernel `K_M` is built on the meaning embeddings with the config's `gamma`
(`cos` for the cosine kernel, otherwise the RBF kernel `exp(-gamma ||a - b||^2)` on
unit-norm rows), the attribute kernel `K_C` on the attribute embeddings with `gamma_attribute`
(default: the same `gamma`), and the joint kernel is the element-wise product
`K_M * K_C`. Then `H(M) = H(K_M)`, `H(C) = H(K_C)`, `H(M, C) = H(K_M * K_C)` and
`H(M | C) = H(M, C) - H(C)` (`uncertainty/vne.py`).

**Token-type masks** (`targeted = low | equidistant`). Kernel entries the token strings
already decide are overwritten before the entropy is taken (`high = 1`, `low = 0.001`):

| alternatives | attribute kernel | meaning kernel |
|---|---|---|
| two different numbers | high | low |
| two punctuation / line-break tokens | high | high |
| function word vs anything (`low`) | low | low |
| function word vs anything (`equidistant`) | on the circumsphere of the content alternatives | same |
| `type_gate=cross-low`: different types (number / punctuation / word) | low (same type: high) | -- |
| `name_mask=hard`: two different capitalised words mid-sentence | high | low |
| `name_mask=hard`: capitalised word vs non-name | low | low |

Function words are the closed-class list in `utils/token_types.py` plus NLTK's
stopwords (without contraction fragments); a token counts only if it starts a word. The
name rule is off at the start of a sentence, heading or list item. Since a masked
config never reads a function-word embedding, the function-word alternatives are not
encoded at all when every VNE config of the run is masked.

**Metric grid.** For each meaning `gamma` in `--vne_grid_gammas` (and each attribute gamma
in `--vne_grid_attribute_gammas`, if given) four configs are scored: the plain one (with
`--vne_grid_targeted`), `+ type_gate=cross-low`, `+ name_mask=hard`, `+ both`; the
last three always use `targeted=low`. The default grid is 8 gammas x 4 = 32 VNE
configs plus SE. The `metric` key of a config is its spec dict serialised, e.g.

```
name: vne_attribute_info: embedding_gamma: 0.1_combination: soft_gamma_diff_meaning: None_gamma_diff_attribute: None_targeted: low_type_gate: cross-low
```

with the optional keys `type_gate`, `name_mask`, `gamma_attribute` appended only when set;
SE's key is `name: se_attribute_info: nli_gamma: None_combination: hard_..._targeted: None`.
`--vne_grid_targeted` takes several modes (`none low`): the plain config is then scored
once per mode. In a run with several `--function_masking` modes SE is stored once per
mode too, the first under its usual key and the others with `targeted: <mode>`.

**Semantic entropy** (`uncertainty/se.py`, adapted from Kuhn et al.'s semantic
uncertainty). The NLI model labels the pairs of a step's alternatives (question + last
sentence of each). Meaning classes group mutually entailing alternatives, attribute classes
group alternatives that entail *or* contradict each other; the entropies are the
Shannon entropies of the class masses. `--se_cluster_mode all_pairs` (default) with
`--se_transitive_closure` (relation chains are propagated through the step's matrix
first; `uq.sh` passes it) is the construction the results were produced with;
`representatives` is the official `SemanticClassesCalculator`.

### Baselines

`--baselines ccp semantic_density kle token_sar` (or `all`) scores four published
estimators next to the method. All four were defined for whole answers or claims; here
each is scored per generation step, with the step's top-`n` alternatives in the role of
the sampled answers and the emitted token in the role of the greedy answer, and its
per-step values are stored like the entropies.

| baseline | per step | model behind it |
|---|---|---|
| CCP (Fadeeva et al., 2024) | `P(entail) / (P(entail) + P(contra))`: the mass of the alternatives that entail the emitted token over the mass of those that entail or contradict it; neutral alternatives are another claim and drop out; a function-word step scores 1 | NLI, `--ellm_model_id` |
| Semantic Density (Qiu and Miikkulainen, 2024) | `sum_i w_i k_i / sum_i w_i` with `k_i = 1 - (P_contra + P_neutral / 2)` between the emitted token and alternative `i`, `w_i` the alternative's probability | NLI, `--ellm_model_id` |
| KLE (Nikitin et al., 2024) | von Neumann entropy of the heat kernel `expm(-t L)` of the semantic graph `W = E + N / 2` over all ordered pairs of alternatives | NLI, `--ellm_model_id` |
| TokenSAR (Duan et al., 2024) | `-log p(token) * R / sum R`, `R` = 1 - similarity of the answer with and without the token | similarity model, `--token_sar_model` |

CCP and Semantic Density are confidences (higher = more certain); negate them to compare
with the entropies. `--ccp_nli_context`, `--ccp_stopwords`,
`--semantic_density_weighting`, `--kle_t` and `--kle_symmetrize` are the estimators' own
options (`python compute_uncertainty.py --help`).

**Running the baselines on the method's models.** A difference between the method and a
baseline should not be a difference between the models they read, so every model is an
option:

* *NLI model.* CCP, Semantic Density, KLE and SE read `--ellm_model_id`: any
  sequence-classification checkpoint with entailment / neutral / contradiction labels,
  a hub id or a directory, e.g. an NLI model finetuned on the pair files of *Finetuning
  the encoders*.
* *Sentence encoders.* `--emb_baselines kle semantic_density ccp` (or `all`) scores the
  three NLI baselines from the kernels of the run's encoders instead
  (`uncertainty/embedding_baselines.py`): KLE and Semantic Density read the step's
  meaning kernel `K_M` exactly as the VNE configs build it, token-type masks included
  (`W = 2 K_M`; `k_i = K_M[emitted, i]`), under every meaning kernel of the run
  (`--emb_baseline_gammas` to choose others). CCP labels an alternative as entailing
  where `K_M` exceeds a meaning threshold, else as contradicting where the attribute
  encoder's kernel `K_C` exceeds an attribute threshold, else as neutral. The two thresholds
  are the best-separating candidates on a file of labelled pairs
  (`--emb_baseline_calibration`, default the finetuning test split
  `finetuning/data/holistic/test.jsonl`), or pinned with
  `--emb_baseline_meaning_threshold` / `--emb_baseline_attribute_threshold`. To score them
  with an encoder that was not finetuned, pass that encoder as `--emb_model_id`.
* *TokenSAR's similarity model.* `--token_sar_model` is the STS cross-encoder of the
  paper by default; `--token_sar_model_type bi-encoder --token_sar_model <encoder>`
  takes cosine similarities from any SentenceTransformer, e.g. the run's
  `--emb_model_id` (which is then not loaded twice).

```bash
# the baselines as published, plus their versions over the run's own encoders
python compute_uncertainty.py ... --ellm_model_id microsoft/deberta-large-mnli \
    --baselines all --emb_baselines all
# the same baselines behind a finetuned NLI model and the meaning encoder
python compute_uncertainty.py ... --ellm_model_id <finetuned NLI model> --baselines all \
    --token_sar_model_type bi-encoder --token_sar_model <meaning encoder>
```

The embedding versions are stored per meaning kernel and function-word mode in
`embedding_baselines`, e.g. `ccp_rbf1_targeted-low_embedding`; their mode is
`--emb_baseline_targeted` when given (`none` = raw kernels), else the
`--function_masking` mode(s), else the mode of the plain VNE configs.

**Function words in every method.** The method masks function-word alternatives inside
its kernels (*Token-type masks*: `low` to everything, in both kernels). SE and the
baselines are scored as published unless `--function_masking low` gives them the same
statement about the same alternatives, the step's function-word mask of
`utils/token_types.py`, each through the relation it reads
(`uncertainty/function_masking.py`):

| estimator | reads | under `low`, a function-word alternative |
|---|---|---|
| VNE configs | meaning and attribute kernel | has kernel value `low` to every other alternative |
| SE | meaning and attribute classes | is a class of its own on both levels |
| CCP | label of each alternative against the emitted token | is neutral: out of both sums (as is every alternative when the emitted token is the function word) |
| Semantic Density | kernel `k_i` to the emitted token | has `k = 0` |
| KLE | edge weight `W_ij` | has no edge |
| TokenSAR | relevance of each emitted token | if emitted: relevance `0.001`, so its score is ~0 |
| `-log p`, token entropy | the step's distribution | unchanged |

One flag sets all of them: `--function_masking low` also puts the VNE grid and the
embedding baselines in `low`, `--function_masking none` puts everything in `none`
(`--vne_grid_targeted` / `--emb_baseline_targeted` override it for the method / the
embedding baselines alone). Unset, SE and the baselines are as published and the method
is in `low`. `--function_masking none low` scores both treatments in one run: the first
mode fills the usual record keys, the other is stored under `function_masked` and as
SE's `targeted: low` entry, and the VNE grid holds the plain config in both modes. The
mask is arithmetic over the cached NLI relations, so `--reuse_nli_clusters` serves
every mode from one NLI pass.

**Decoding** (`decoding/`). The same two kernels over a live step's top-`N` view give
the empirical Bayes risk `R_j = sum_i eta_i K_C[j,i] (1 - K_M[j,i])` whose argmin
`mbr` emits (`mbr_original` drops the attribute gate, `mbr_attr` divides by the attribute mass);
`cond_beam` / `cond_beam_attr` branch a beam only where `H(M | C)` of the step exceeds
a threshold and into the alternatives a branch rule selects; `sem_beam` is HF beam
search with `H(M | C)` and `R` added to the pruning score. `--kernel_masks` applies the
token-type masks above to every kernel the decoders read. `greedy`, `sampling`, `beam`
run through `model.generate`; `dola` and `contrastive` run the reference
implementations from their `custom_generate` repositories (`transformers-community/dola`,
`transformers-community/contrastive-search`).

### Finetuning the encoders

The meaning and attribute encoders are sentence-transformers finetuned on pairs of a
sentence prefix and the same prefix with its last word swapped -- the situation the
kernels face at inference time, where a step's alternatives differ in their last token
only. Each pair carries the raw NLI label of the swap (entailment `1`, neutral `0`,
contradiction `-1`); `finetuning/data.py` documents the file format.

**Stage 0, pairs.** `generate_nli_pairs.py` cuts sentences at content words, function
words and numbers and generates the alternatives per word type: WordNet synonyms
(entailment) and antonyms (contradiction) inflected back to the original tag, truncated
noun / sibling pairs (contradiction, a word emitted subword by subword), same-subtype
function words and adjective / noun swaps after an article (neutral), and numbers
differing in the last digit (contradiction). The docstring of the script lists the
cases; `--split_dir` also writes the `train` / `val` / `test` split the trainer reads,
grouped by prefix so no prefix is seen in two splits.

```bash
python generate_nli_pairs.py --corpus brown --max_sents 4000 \
    --n_functionals 400 --n_nouns 400 --n_adjectives 400 --n_adverbs 400 --n_verbs 400 \
    --n_numbers 200 -o pairs/brown.csv --split_dir finetuning/data/holistic
# -> pairs/brown.csv, finetuning/data/holistic/{train,val,test}.jsonl
```

The pair set is a function of `--seed` alone: the cut points and random draws follow
the seed, and `utils/nli_lexicon.py` sorts the WordNet hypernym / hyponym pointers
(which nltk keeps in sets, i.e. in per-process hash order) before reading them.

**Stage 0', training.** `finetune_embedding.py` maps the raw label to the cosine target
of the view it trains (`--kernel_task`), trains with `CosineSimilarityLoss`, keeps the
checkpoint with the widest margin between the target classes on the validation pairs,
scores the test pairs and saves every trial to `<output_dir>/tune_<approach>/<run_name>`:

```bash
# the attribute encoder: entailment and contradiction close (same attribute), neutral far
python finetune_embedding.py --model_name sentence-transformers/all-MiniLM-L6-v2 \
    --approach holistic --kernel_task attribute_dispersion --loss_type cosine_attribute \
    --finetune_mode full --learning_rate 1e-5
# the meaning encoder: entailment close, neutral and contradiction far
python finetune_embedding.py --model_name sentence-transformers/all-MiniLM-L6-v2 \
    --approach holistic --kernel_task meaning_dispersion --loss_type cosine_meaning \
    --finetune_mode full --learning_rate 1e-5
# -> encoders/tune_holistic/tune_all-MiniLM-L6-v2_holistic_attribute_dispersion_cosine_attribute_mean_full_lr1e-05
#    encoders/tune_holistic/tune_all-MiniLM-L6-v2_holistic_meaning_dispersion_cosine_meaning_mean_full_lr1e-05
#    encoders/hp_search_holistic_<kernel_task>_<loss_type>_full.csv   (one row per trial)
```

These two directories are the `EMB_MEANING` / `EMB_ATTRIBUTE` (`--emb_model_id` /
`--emb_model_id_deltas`) of the reported runs. `--finetune_mode full` trains every
encoder weight and sweeps `--learning_rate`; the default `lora` attaches a LoRA
adapter over the attention projections and sweeps the rank (16 / 32 / 64) instead --
pass `--learning_rate 2e-4` for a fresh adapter, and read `base_cos` in the results CSV
(the mean cosine to the base model's embeddings) before trusting a trial: ~1.0 means the
run changed nothing. `--kernel_task nested --loss_type cosine_nested` (or `disjoint`)
trains one two-view encoder with `finetuning/losses.py`, whose attribute block is
`[0:256]` and whose meaning block is `[0:d]` (nested) or `[256:d]` (disjoint); the run
name keeps the layout word, which is how the loaders recover it (*Encoders* below).
Gemma encoders get the `Classification` prompt on every training and evaluation input,
matching `models/embedders.py`. `--data_dir` points at any directory holding
`train.jsonl` / `val.jsonl` / `test.jsonl` (default `finetuning/data/<approach>`).

### Encoders

Any SentenceTransformer id or directory works for `--emb_model_id` /
`--emb_model_id_deltas`. A checkpoint whose path contains `tune` and `nested` or
`disjoint` is read as a two-view encoder (attribute = dims `[0:256]`, meaning = `[0:d]` or
`[256:d]`; `--emb_model_id_deltas` is then ignored). Gemma encoders get
EmbeddingGemma's `Classification` prompt and run in bfloat16 under `--emb_fp16`. LoRA
directories (`adapter_model.safetensors`) are checked after loading and adapters the
loader dropped are restored (`utils/peft_adapters.py`).
