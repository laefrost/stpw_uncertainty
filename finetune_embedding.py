"""Finetune a sentence encoder into an attribute (aboutness) or meaning (agreement) encoder.

Adapted from the sentence-transformers training overview
(https://sbert.net/docs/sentence_transformer/training_overview.html).

The post-hoc pipeline and the decoders read two kernels over a step's alternatives:
the meaning kernel (do two continuations say the same thing?) and the attribute kernel
(are they about the same attribute?). Each is built on an encoder finetuned here from
NLI-labelled prefix pairs (``generate_nli_pairs.py`` writes them; ``finetuning/data.py``
documents the file format), with the raw label mapped to the cosine target of the
requested view:

    --kernel_task attribute_dispersion --loss_type cosine_attribute   the attribute encoder
    --kernel_task meaning_dispersion   --loss_type cosine_meaning     the meaning encoder
    --kernel_task nested|disjoint      --loss_type cosine_nested|cosine_disjoint
                                       one two-view encoder carrying both (utils/nested_views.py)

A run sweeps a small grid (LoRA rank, or the learning rate for a full finetune),
selects every trial's checkpoint by the margin evaluator on the validation pairs,
scores the test pairs, and saves each trial to ``<output_dir>/tune_<approach>/<run_name>``.
The run name carries the kernel task and the loss, which is how
``utils.nested_views.embedding_layout`` recovers a two-view layout at inference time.
"""
import argparse
import gc
import itertools
import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, TaskType
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments)
from sentence_transformers.losses import CosineSimilarityLoss
from transformers import TrainerCallback

from finetuning.data import KERNEL_TASKS, evaluator_inputs, load_pair_splits, view_layout
from finetuning.evaluators import MarginEvaluator, NestedMarginEvaluator
from finetuning.losses import MatryoshkaKernelLoss, levels_for_layout
from models.embedders import GEMMA_PROMPT_NAME
from models.pooling import LastContentTokenPooling
from utils.nested_views import view_slices
# LoRA weights are written by sentence-transformers / transformers with PEFT's wrapper
# prefix still on every key, while the loader looks them up without it. The repair (and
# the load-time guard the pipeline runs) live in utils.peft_adapters.
from utils.peft_adapters import repair_adapter_checkpoint

logger = logging.getLogger(__name__)

# TF32 matmuls on Ampere+ GPUs: a free speedup, a no-op elsewhere.
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

LOSS_TYPES = ("cosine_attribute", "cosine_meaning", "cosine_nested", "cosine_disjoint")

#: Default learning rate per finetuning mode. 2e-5 is the usual rate for finetuning a
#: transformer end to end and stays the LoRA default so adapters already trained with
#: it remain reproducible -- but it is far too low for a *new* adapter: lora_B starts
#: at zero, and an r=1 MiniLM run at 2e-5 moved its base weights by 0.02%, i.e. scored
#: exactly like the untouched model. Pass --learning_rate 2e-4 for a fresh LoRA run.
DEFAULT_LEARNING_RATE = {"full": 3e-5, "lora": 2e-5}

#: Pooling heads swept per mode when the caller names none. ``last`` replaces the
#: pretrained mean-pooling head with LastContentTokenPooling, which suits decoder-style
#: encoders but discards what a BERT-style model (MiniLM, bge) was distilled to produce.
DEFAULT_POOLINGS = {"full": ["mean"], "lora": ["mean"]}

#: LoRA grid: rank x (alpha / rank) x dropout.
LORA_GRID = {"r": [16, 32, 64], "alpha_r_ratio": [2], "lora_dropout": [0.1]}

# Only used if a Gemma checkpoint ships no prompt under GEMMA_PROMPT_NAME.
GEMMA_PROMPT_FALLBACK = "task: classification | query: "


def model_prompt(model_name: str, model: SentenceTransformer = None) -> str | None:
    """The task prefix to prepend to both sentences, or None if the model has none.

    EmbeddingGemma expects a task prefix in front of every input, and the pipeline
    embeds with the ``Classification`` prompt (``models/embedders.py``). Training on bare
    sentence pairs would fit the encoder to inputs it never sees at inference, so the
    same prefix is prepended during training and evaluation. The other base models
    (MiniLM, mpnet, ...) train on bare sentence pairs.
    """
    if "gemma" not in model_name.lower():
        return None
    prompt = (getattr(model, "prompts", None) or {}).get(GEMMA_PROMPT_NAME)
    if prompt is None:
        logger.warning(f"{model_name} defines no {GEMMA_PROMPT_NAME!r} prompt; falling back "
                       f"to {GEMMA_PROMPT_FALLBACK!r}.")
        prompt = GEMMA_PROMPT_FALLBACK
    return prompt


def lora_target_modules(model_name: str) -> list[str]:
    """The attention projections LoRA attaches to.

    Gemma encoders use the Gemma3 names (``q_proj`` / ``k_proj`` / ``v_proj`` /
    ``o_proj``); the BERT-style ``query`` / ``key`` / ``value`` of MiniLM and friends do
    not exist there, and LoRA would attach to nothing.
    """
    if "gemma" in model_name.lower():
        return ["q_proj", "k_proj", "v_proj", "o_proj"]
    return ["query", "key", "value"]


class RepairAdapterCheckpoints(TrainerCallback):
    """Repairs each LoRA checkpoint as soon as the trainer has written it."""

    def on_save(self, args, state, control, **kwargs):
        checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if repair_adapter_checkpoint(checkpoint):
            logger.debug(f"Repaired adapter keys in {checkpoint}")


def representation_shift(model, model_name, sentences, prompt=None, batch_size=64):
    """Mean cosine between this model's embeddings and the untouched base model's.

    ~1.0 means training changed nothing any downstream kernel can see. That failure is
    invisible in the loss curve and in the margin scores: an adapter whose lora_B never
    leaves zero trains, logs a falling loss, saves, and then embeds exactly like the
    base model. Anything above ~0.999 is a no-op run. NaN if the base model cannot be
    re-loaded: a diagnostic must not take a finished trial down with it.
    """
    if len(sentences) == 0:
        return float("nan")
    try:
        base = SentenceTransformer(model_name)
        base.tokenizer.truncation_side = "left"
        kwargs = {"prompt": prompt} if prompt else {}
        ems_base = base.encode(list(sentences), batch_size=batch_size, show_progress_bar=False,
                               normalize_embeddings=True, convert_to_numpy=True, **kwargs)
        ems_tuned = model.encode(list(sentences), batch_size=batch_size, show_progress_bar=False,
                                 normalize_embeddings=True, convert_to_numpy=True, **kwargs)
        del base
        return float(np.mean(np.sum(ems_base * ems_tuned, axis=1)))
    except Exception:
        logger.warning(f"Could not measure the shift against the base model "
                       f"'{model_name}':\n{traceback.format_exc()}")
        return float("nan")


def create_training_args(run_name, checkpoint_dir, num_epochs=3, batch_size=64,
                         metric_for_best_model="eval_margin_margin", greater_is_better=True,
                         prompt=None, learning_rate=DEFAULT_LEARNING_RATE["lora"], eval_steps=100):
    """The trainer's arguments: best checkpoint by the margin evaluator, precision by
    hardware (bf16 on Ampere+, fp16 on older CUDA, fp32 on CPU), ``prompt`` prepended to
    both sentence columns of every batch when set."""
    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    return SentenceTransformerTrainingArguments(
        prompts={"sentence1": prompt, "sentence2": prompt} if prompt else None,
        output_dir=str(Path(checkpoint_dir) / run_name),
        num_train_epochs=num_epochs,
        report_to="none",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        fp16=use_cuda and not use_bf16,
        bf16=use_bf16,
        dataloader_num_workers=4 if use_cuda else 0,
        dataloader_pin_memory=use_cuda,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        logging_steps=50,
        logging_first_step=True,
        run_name=run_name,
        load_best_model_at_end=True,
        metric_for_best_model=metric_for_best_model,
        greater_is_better=greater_is_better,
    )


def run_trial(config, datasets, model_name, output_dir, num_epochs=3, batch_size=64,
              loss_type="cosine_attribute", kernel_task="attribute_dispersion", approach="holistic",
              eval_steps=100):
    """Train one configuration; returns ``(test_metrics, save_path)``.

    ``config["finetune_mode"]`` picks how the model is trained: ``"lora"`` attaches an
    adapter over the attention projections (``r`` / ``alpha_r_ratio`` / ``lora_dropout``
    from the config); ``"full"`` trains every encoder weight, and the learning rate is
    the knob instead -- meant for the small sentence encoders (MiniLM-L6 is 22M
    parameters), where a rank-limited adapter is the binding constraint rather than a
    memory saving. ``test_metrics`` carries the test evaluator's scores plus
    ``base_cos``, the representation shift against the untouched base model.
    """
    pooling = config["pooling"]
    mode = config.get("finetune_mode", "lora")
    if mode not in ("lora", "full"):
        raise ValueError(f"config['finetune_mode'] must be 'lora' or 'full', got {mode!r}")
    learning_rate = float(config.get("learning_rate", DEFAULT_LEARNING_RATE[mode]))

    stem = f"tune_{model_name.split('/')[-1]}_{approach}_{kernel_task}_{loss_type}_{pooling}"
    if mode == "lora":
        r, alpha_r_ratio, lora_dropout = config["r"], config["alpha_r_ratio"], config["lora_dropout"]
        run_name = f"{stem}_r{r}_scale{alpha_r_ratio}_d{str(lora_dropout).replace('.', '')}"
    else:
        # The LoRA knobs mean nothing here, so the learning rate takes their place in the
        # name: it is what a full sweep varies, and two trials must not share a directory.
        run_name = f"{stem}_full_lr{learning_rate:g}"
    logger.info(f"--- Trial: {run_name} ---")

    model = SentenceTransformer(model_name)
    model.tokenizer.truncation_side = "left"
    prompt = model_prompt(model_name, model)
    if prompt:
        logger.info(f"Using prompt {prompt!r} ({GEMMA_PROMPT_NAME}) for train and eval inputs.")

    train_dataset, eval_dataset, test_dataset = datasets
    val_s1, val_s2, val_scores = evaluator_inputs(eval_dataset)
    test_s1, test_s2, test_scores = evaluator_inputs(test_dataset if test_dataset is not None
                                                     else eval_dataset)

    # The blocks the loss shapes and the blocks the evaluators score are the same
    # slices, derived once from the layout and the encoder's actual output width.
    layout = view_layout(kernel_task, loss_type)
    if layout:
        attribute_block, meaning_block = view_slices(layout, model.get_sentence_embedding_dimension())
        logger.info(f"{layout} layout: attribute dims {attribute_block}, meaning dims {meaning_block}")

        def make_evaluator(s1, s2, scores):
            return NestedMarginEvaluator(s1, s2, scores, attribute_dim=attribute_block,
                                         meaning_dim=meaning_block, prompt=prompt)
        metric_for_best_model = "eval_nested_combined"
    else:
        def make_evaluator(s1, s2, scores):
            return MarginEvaluator(s1, s2, scores, metric="cosine", loss_type=loss_type,
                                   kernel_task=kernel_task, prompt=prompt)
        metric_for_best_model = "eval_margin_margin"

    test_evaluator = make_evaluator(test_s1, test_s2, test_scores)
    logger.info(f"Test margins before training: {test_evaluator(model)}")

    if pooling == "last":
        model[1] = LastContentTokenPooling(model[0].get_word_embedding_dimension())

    if mode == "lora":
        lora_alpha = max(1, int(r * alpha_r_ratio))
        peft_config = LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, inference_mode=False,
                                 r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                 target_modules=lora_target_modules(model_name))
        # add_adapter (not get_peft_model) is the supported route: since ST 5.x
        # Transformer.auto_model is a read-only property over .model, so assigning the
        # PeftModel to it registers a *second* child module and breaks every save/load.
        model.add_adapter(peft_config)
    else:
        # Explicit rather than assumed: a checkpoint that ships frozen parameters would
        # otherwise train only the head, silently.
        for param in model.parameters():
            param.requires_grad_(True)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"{run_name}: {mode} finetuning, lr={learning_rate:g} -- "
                f"{trainable:,}/{total:,} parameters trainable ({trainable / total:.1%})")

    if layout:
        loss = MatryoshkaKernelLoss(
            model, levels=levels_for_layout(layout, model.get_sentence_embedding_dimension()))
    else:
        loss = CosineSimilarityLoss(model)

    args = create_training_args(run_name, Path(output_dir) / "checkpoints", num_epochs,
                                batch_size, metric_for_best_model=metric_for_best_model,
                                prompt=prompt, learning_rate=learning_rate, eval_steps=eval_steps)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train_dataset,
                                         eval_dataset=eval_dataset, loss=loss,
                                         evaluator=make_evaluator(val_s1, val_s2, val_scores))
    if mode == "lora":
        trainer.add_callback(RepairAdapterCheckpoints())  # full checkpoints have no adapter file
    trainer.train()

    test_metrics = dict(test_evaluator(model))
    test_metrics["base_cos"] = representation_shift(model, model_name, val_s1[:256], prompt=prompt)
    logger.info(f"Trial {run_name}: test metrics {test_metrics}")

    save_path = Path(output_dir) / f"tune_{approach}" / run_name
    save_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_path))
    repair_adapter_checkpoint(save_path)

    del model, trainer, loss
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return test_metrics, str(save_path)


def tune_hyperparams(model_name, train_path, val_path, test_path, output_dir, num_epochs=3,
                     batch_size=64, kernel_task="attribute_dispersion", loss_type="cosine_attribute",
                     approach="holistic", finetune_mode="lora", learning_rates=None,
                     poolings=None, oversample_targets=None, target_frac=0.3, eval_steps=100,
                     seed=42):
    """Grid search over pooling x (LoRA rank | learning rate); every trial is saved.

    ``finetune_mode="full"`` trains every encoder weight and sweeps the learning rate
    in place of the (then meaningless) rank / alpha / dropout axes. Results go to
    ``<output_dir>/hp_search_<approach>_<kernel_task>_<loss_type>[_full].csv``, one row
    per trial with its test metrics and save path.
    """
    if finetune_mode not in DEFAULT_LEARNING_RATE:
        raise ValueError(f"finetune_mode must be 'lora' or 'full', got {finetune_mode!r}")
    if loss_type not in LOSS_TYPES:
        raise ValueError(f"loss_type must be one of {LOSS_TYPES}, got {loss_type!r}")
    layout = view_layout(kernel_task, loss_type)
    if layout and kernel_task not in ("nested", "disjoint"):
        raise ValueError(f"--loss_type {loss_type} trains a two-view encoder; pair it with "
                         f"--kernel_task {layout} so the scores stay raw.")
    if kernel_task in ("nested", "disjoint") and not layout:
        raise ValueError(f"--kernel_task {kernel_task} needs the matching two-view loss "
                         f"(cosine_{kernel_task}).")

    pooling_axis = list(poolings) if poolings else list(DEFAULT_POOLINGS[finetune_mode])
    lr_axis = ([float(lr) for lr in learning_rates] if learning_rates
               else [DEFAULT_LEARNING_RATE[finetune_mode]])
    param_grid = {"finetune_mode": [finetune_mode], "pooling": pooling_axis,
                  "learning_rate": lr_axis}
    if finetune_mode == "lora":
        param_grid.update(LORA_GRID)
    keys = list(param_grid)
    configs = [dict(zip(keys, vals)) for vals in itertools.product(*param_grid.values())]
    logger.info(f"Hyperparameter search: {len(configs)} configurations")

    datasets = load_pair_splits(train_path, val_path, test_path, kernel_task=kernel_task,
                                oversample_targets=oversample_targets, target_frac=target_frac,
                                seed=seed)

    results, best = [], (float("-inf"), None, None)
    for i, config in enumerate(configs, 1):
        logger.info(f"Trial {i}/{len(configs)}: {config}")
        try:
            scores, save_path = run_trial(config, datasets, model_name, output_dir, num_epochs,
                                          batch_size, loss_type, kernel_task, approach, eval_steps)
        except Exception:
            logger.error(f"Trial {i} failed:\n{traceback.format_exc()}")
            continue
        row = dict(config)
        if finetune_mode == "lora":
            row["lora_alpha"] = max(1, int(config["r"] * config["alpha_r_ratio"]))
        row.update(scores)
        row["save_path"] = save_path
        results.append(row)
        primary = next(iter(scores.values()))  # the evaluator's primary metric comes first
        if primary > best[0]:
            best = (primary, config, save_path)

    logger.info(f"Hyperparameter search completed: {len(results)} trials run.")
    suffix = "_full" if finetune_mode == "full" else ""
    results_csv = Path(output_dir) / f"hp_search_{approach}_{kernel_task}_{loss_type}{suffix}.csv"
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(results_csv, index=False)
    logger.info(f"Results saved to {results_csv}")
    logger.info(f"Best test margin={best[0]:.4f}  config={best[1]}, save_path={best[2]}")
    return pd.DataFrame(results), best[2]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Finetune a sentence-transformer encoder (LoRA or full) into an attribute, "
                    "meaning or two-view encoder via a small hyperparameter search.")
    parser.add_argument("--model_name", type=str, default="sentence-transformers/all-MiniLM-L6-v2",
                        help="Base sentence-transformer model to finetune.")
    parser.add_argument("--approach", type=str, default="holistic",
                        help="Name of the pair set (part of the run name and, unless "
                             "--data_dir is given, of the data directory).")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Directory with train.jsonl, val.jsonl and test.jsonl "
                             "(default finetuning/data/<approach>). See finetuning/data.py "
                             "for the pair format; generate_nli_pairs.py --split_dir writes it.")
    parser.add_argument("--output_dir", type=str, default="encoders",
                        help="Trials are saved to <output_dir>/tune_<approach>/<run_name>, "
                             "trainer checkpoints to <output_dir>/checkpoints/<run_name>, the "
                             "results CSV and training.log next to them.")
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_steps", type=int, default=100,
                        help="Evaluate (and checkpoint) every this many steps.")
    parser.add_argument("--kernel_task", type=str, default="attribute_dispersion", choices=KERNEL_TASKS,
                        help="Score transformation / view to train. 'nested' and 'disjoint' "
                             "leave the score raw and select the two-view geometry instead: "
                             "'nested' puts the attribute view in a prefix of the meaning view, "
                             "'disjoint' gives each view its own block (utils/nested_views.py).")
    parser.add_argument("--loss_type", type=str, default="cosine_attribute", choices=LOSS_TYPES,
                        help="cosine_attribute / cosine_meaning: CosineSimilarityLoss on the remapped "
                             "score. cosine_nested / cosine_disjoint: the two-view loss -- pair "
                             "each with the matching --kernel_task.")
    parser.add_argument("--finetune_mode", type=str, default="lora", choices=["lora", "full"],
                        help="lora: an adapter over the attention projections (default), swept "
                             "over the ranks 16 / 32 / 64. full: every encoder weight, sweeping "
                             "the learning rate instead -- meant for the small encoders.")
    parser.add_argument("--learning_rate", type=float, nargs="+", default=None,
                        help="Learning rate(s) to sweep. Defaults to 3e-5 for full and 2e-5 for "
                             "lora -- but 2e-5 is a full-finetuning rate, so pass ~2e-4 for a "
                             "new adapter (see DEFAULT_LEARNING_RATE).")
    parser.add_argument("--pooling", type=str, nargs="+", default=None, choices=["mean", "last"],
                        help="Pooling head(s) to sweep (default: mean). 'last' pools the token "
                             "before [SEP] and suits decoder-style encoders.")
    parser.add_argument("--oversample_targets", type=float, nargs="+", default=None,
                        help="Raw score value(s) (-1, 0, 1) to oversample in the training pairs "
                             "until each reaches --target_frac of the rest. Off by default.")
    parser.add_argument("--target_frac", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(format="%(asctime)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S",
                        level=logging.INFO,
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(output_dir / "training.log")])
    data_dir = Path(args.data_dir) if args.data_dir else Path("finetuning") / "data" / args.approach
    paths = {split: data_dir / f"{split}.jsonl" for split in ("train", "val", "test")}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Pair file(s) not found: {missing}. Write them with "
                                f"generate_nli_pairs.py --split_dir {data_dir} or point "
                                f"--data_dir at a directory holding train/val/test.jsonl.")
    return tune_hyperparams(
        model_name=args.model_name, train_path=paths["train"], val_path=paths["val"],
        test_path=paths["test"], output_dir=output_dir, num_epochs=args.num_epochs,
        batch_size=args.batch_size, kernel_task=args.kernel_task, loss_type=args.loss_type,
        approach=args.approach, finetune_mode=args.finetune_mode,
        learning_rates=args.learning_rate, poolings=args.pooling,
        oversample_targets=args.oversample_targets, target_frac=args.target_frac,
        eval_steps=args.eval_steps, seed=args.seed)


if __name__ == "__main__":
    main()
