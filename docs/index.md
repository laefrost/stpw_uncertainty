---
layout: default
---

At every generation step, an LLM chooses among alternative next tokens. Some of those
alternatives say the same thing, some say different things about the same attribute, and
some are about something else entirely. This repository separates the three cases by
embedding a step's top-`n` alternatives in two spaces:

- a **meaning** space: do two continuations say the same thing?
- an **attribute** space: are they about the same attribute?

The attribute-conditional entropy <code>H(M &#124; C)</code> is the uncertainty about the
meaning that remains once the attribute is fixed. It is the quantity the uncertainty
scores and the decoders are built on.

## What is in the repository

**Post-hoc uncertainty** (`compute_uncertainty.py`).
For every step of a stored generation, the alternatives are embedded twice, and
probability-weighted kernel von Neumann entropies give `H(M)`, `H(C)`, `H(M, C)` and
<code>H(M &#124; C)</code>. The same four quantities are computed by semantic entropy over
NLI-derived classes. Token entropy and negative log-probability are stored alongside, and
four published estimators adapted to the generation step can be scored on request:
Claim-Conditioned Probability, Semantic Density, Kernel Language Entropy and TokenSAR.

**Decoding** (`decode_answers.py`).
Attribute-conditional Bayes-optimal (MBR) decoding and its attribute-aware variant,
attribute-conditional beam search and a semantically steered beam search. The baselines
are greedy, sampling, beam, DoLa and contrastive search, and every strategy writes the
same record format.

**Encoder finetuning** (`generate_nli_pairs.py`, `finetune_embedding.py`).
NLI-labelled prefix pairs and the training runs that turn a sentence encoder into the
attribute encoder, the meaning encoder, or one two-view encoder carrying both.

## The method in brief

For a kernel matrix `K` over a step's `n` alternatives with probabilities `p`:

```
H(K) = - sum_i lambda_i log lambda_i / log n
lambda = eigenvalues of diag(sqrt p) K diag(sqrt p)
```

The meaning kernel `K_M` is built on the meaning embeddings, the attribute kernel `K_C` on
the attribute embeddings, and the joint kernel is their element-wise product:

```
H(M)     = H(K_M)
H(C)     = H(K_C)
H(M, C)  = H(K_M * K_C)
H(M | C) = H(M, C) - H(C)
```

The decoders read the same two kernels over a live step. MBR decoding emits the
alternative with the lowest empirical Bayes risk:

```
R_j = sum_i eta_i K_C[j,i] (1 - K_M[j,i])
```

## Quick start

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt_tab'); nltk.download('stopwords')"
```

Sample one answer per prompt and store every step's top-`k` logits:

```bash
python generate_answers.py --model_id mistralai/Mistral-7B-Instruct-v0.3 \
    --dataset factscore_bio --task_type bio --num_samples 200 --exp_name runs/mistral
```

Score the generations with the meaning encoder, the attribute encoder and the NLI model:

```bash
python compute_uncertainty.py --model_id mistralai/Mistral-7B-Instruct-v0.3 \
    --dataset factscore_bio --task_type bio --exp_name runs/mistral --n 10 \
    --emb_model_id <meaning encoder> --emb_model_id_deltas <attribute encoder> \
    --ellm_model_id microsoft/deberta-large-mnli --se_transitive_closure --emb_fp16 --nli_fp16
```

Decode under one of the strategies:

```bash
python decode_answers.py --model_id mistralai/Mistral-7B-Instruct-v0.3 \
    --dataset factscore_bio --task_type bio --num_samples 200 --exp_name runs/mistral \
    --emb_model_id <meaning encoder> --emb_model_id_deltas <attribute encoder> \
    --decoding_strategy mbr --top_n 20
```

## Documentation

The [README](https://github.com/laefrost/stpw_uncertainty#readme) is the full reference:

- [Requirements](https://github.com/laefrost/stpw_uncertainty#requirements) and [installation](https://github.com/laefrost/stpw_uncertainty#installation)
- [Tutorial: running the three stages](https://github.com/laefrost/stpw_uncertainty#tutorial)
- [Reproducing the experiments](https://github.com/laefrost/stpw_uncertainty#reproducing-the-experiments)
- [Generation file format](https://github.com/laefrost/stpw_uncertainty#generation-files-the-input-of-compute_uncertaintypy)
- [Output file format](https://github.com/laefrost/stpw_uncertainty#output-files)
- [Method details, token-type masks and the metric grid](https://github.com/laefrost/stpw_uncertainty#method)
- [Baselines](https://github.com/laefrost/stpw_uncertainty#baselines)
- [Finetuning the encoders](https://github.com/laefrost/stpw_uncertainty#finetuning-the-encoders)
