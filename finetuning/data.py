"""Reading and remapping the NLI-labelled prefix pairs the encoders are finetuned on.

A pair file has one row per (prefix, alternative prefix) pair with the columns
``sentence1``, ``sentence2`` and ``score``, where ``score`` is the raw NLI label
(entailment ``1``, neutral ``0``, contradiction ``-1``). ``generate_nli_pairs.py``
writes such files; ``premise`` / ``hypothesis`` are accepted as the sentence columns
too, and every other column is ignored.

``kernel_task`` turns the raw label into the cosine target one *view* should learn:

    attribute_dispersion     entailment & contradiction -> 1, neutral -> 0   (E = C < N)
    meaning_dispersion       entailment -> 1, neutral & contradiction -> 0   (E < N = C)
    attribute_contradiction  E -> 1, C -> sqrt(2)/2, N -> 0
    meaning_contradiction    E -> 1, N -> sqrt(2)/2, C -> 0
    nested / disjoint        the score stays raw; the two-view loss derives both targets

``finetuning.losses.kernel_target`` is the tensor twin of :func:`apply_kernel_task`.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset

logger = logging.getLogger(__name__)

#: The kernel tasks ``finetune_embedding.py`` accepts, in the order its parser lists them.
KERNEL_TASKS = ("attribute_dispersion", "meaning_dispersion", "attribute_contradiction",
                "meaning_contradiction", "nested", "disjoint")

#: Raw NLI label convention shared with ``generate_nli_pairs.py``.
LABEL_TO_SCORE = {"contradiction": -1, "neutral": 0, "entailment": 1}


def load_jsonl(path) -> pd.DataFrame:
    return pd.read_json(Path(path), lines=True)


def save_jsonl(data, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)
    data.to_json(path, orient="records", lines=True, force_ascii=False)


def read_pairs(path) -> pd.DataFrame:
    """Read a pair file (.jsonl, .json, .csv, .xlsx) into a DataFrame.

    ``premise`` / ``hypothesis`` are renamed to ``sentence1`` / ``sentence2`` when the
    latter are absent, so files written under either convention load the same way.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        df = load_jsonl(path)
    elif suffix == ".json":
        df = pd.read_json(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported pair file extension {suffix!r} for {path}")

    if "premise" in df.columns and "sentence1" not in df.columns:
        df = df.rename(columns={"premise": "sentence1"})
    if "hypothesis" in df.columns and "sentence2" not in df.columns:
        df = df.rename(columns={"hypothesis": "sentence2"})
    missing = [c for c in ("sentence1", "sentence2", "score") if c not in df.columns]
    if missing:
        raise ValueError(f"{path} lacks the column(s) {missing}; a pair file needs "
                         f"sentence1, sentence2 (or premise, hypothesis) and score.")
    return df


def apply_kernel_task(df: pd.DataFrame, kernel_task: str) -> pd.DataFrame:
    """Remap the raw ``score`` column of ``df`` in place according to ``kernel_task``.

    Unknown tasks and the two-view tasks (``nested`` / ``disjoint``) leave the scores
    unchanged.
    """
    if kernel_task == "meaning_dispersion":
        df["score"] = np.where(df["score"].isin([0, -1]), 0, 1)
    elif kernel_task == "meaning_contradiction":
        df["score"] = np.select([df["score"] == -1, df["score"] == 0],
                                [0, np.sqrt(2) / 2], default=1)
    elif kernel_task == "attribute_contradiction":
        df["score"] = np.select([df["score"] == -1, df["score"] == 0],
                                [np.sqrt(2) / 2, 0], default=1)
    elif kernel_task == "attribute_dispersion":
        df["score"] = np.where(df["score"].isin([1, -1]), 1, 0)
    return df


def view_layout(kernel_task: str, loss_type: str) -> str | None:
    """``'disjoint'`` / ``'nested'`` / ``None`` -- the two-view geometry a run trains.

    Read off both names because either one can carry it (``--kernel_task disjoint
    --loss_type cosine_disjoint`` is the normal spelling, but the loss alone is
    enough), and because both then have to agree: the loss shapes the blocks the
    evaluator scores. 'disjoint' wins a mixed pair, matching
    ``utils.nested_views.embedding_layout``, which recovers the same answer from the
    run name at inference time.
    """
    names = f"{kernel_task}_{loss_type}"
    if "disjoint" in names:
        return "disjoint"
    if "nested" in names:
        return "nested"
    return None


def _clean_split(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].fillna("").astype(str)
        else:
            df[col] = df[col].fillna(0)
    for col in ("sentence1", "sentence2"):
        df[col] = df[col].astype(str)
    df["score"] = df["score"].astype(float)
    return df


def oversample(train_df: pd.DataFrame, targets, target_frac: float = 0.2, seed: int = 42):
    """Duplicate the rows whose raw ``score`` is in ``targets`` until each reaches
    about ``target_frac`` of the rest, then reshuffle.

    Applied before the kernel-task remap, so the raw targets are still distinguishable.
    """
    if not 0 < target_frac < 1:
        raise ValueError(f"target_frac must be in (0, 1), got {target_frac}")
    targets = [targets] if np.isscalar(targets) else list(targets)
    for target_value in targets:
        is_minority = train_df["score"] == target_value
        n_c = int(is_minority.sum())
        n_o = len(train_df) - n_c
        if n_c == 0:
            logger.warning(f"No samples with score == {target_value} to oversample; skipping.")
            continue
        k = max(1, int((target_frac * n_o) / (n_c * (1 - target_frac))))
        if k > 1:
            extra = pd.concat([train_df[is_minority]] * (k - 1), ignore_index=True)
            train_df = pd.concat([train_df, extra], ignore_index=True)
            logger.info(f"Oversampled score == {target_value}: {n_c} -> {n_c * k} "
                        f"(k={k}, target_frac={target_frac})")
    return train_df.sample(frac=1, random_state=seed).reset_index(drop=True)


def load_pair_splits(train_path, val_path, test_path=None, kernel_task="og",
                     oversample_targets=None, target_frac=0.2, seed=42):
    """Load train / val / test pair files as HuggingFace ``Dataset``s.

    Every split gets the same preprocessing (dtype cleanup, ``kernel_task`` remap);
    only the training split is oversampled, and only when ``oversample_targets`` is
    given. Returns ``(train, val, test)`` with ``test`` None when no path is given.
    """
    logger.info(f"Loading pairs from {train_path}, {val_path} and {test_path}")
    train_df = _clean_split(read_pairs(train_path))
    val_df = _clean_split(read_pairs(val_path))
    test_df = _clean_split(read_pairs(test_path)) if test_path is not None else None
    logger.info(f"Train pairs: {train_df.shape}, val pairs: {val_df.shape}"
                + (f", test pairs: {test_df.shape}" if test_df is not None else ""))

    if oversample_targets is not None:
        train_df = oversample(train_df, oversample_targets, target_frac, seed)

    train_df = apply_kernel_task(train_df, kernel_task)
    val_df = apply_kernel_task(val_df, kernel_task)
    if test_df is not None:
        test_df = apply_kernel_task(test_df, kernel_task)
    logger.info(f"Score range -- train: [{train_df['score'].min()}, {train_df['score'].max()}], "
                f"val: [{val_df['score'].min()}, {val_df['score'].max()}]")

    def to_dataset(df):
        return Dataset.from_pandas(df[["sentence1", "sentence2", "score"]], preserve_index=False)

    return (to_dataset(train_df), to_dataset(val_df),
            to_dataset(test_df) if test_df is not None else None)


def evaluator_inputs(dataset):
    """``(sentences1, sentences2, scores)`` lists of a split, for the evaluators."""
    return ([str(s) for s in dataset["sentence1"]],
            [str(s) for s in dataset["sentence2"]],
            [float(s) for s in dataset["score"]])


def split_pairs(df: pd.DataFrame, out_dir, seed: int = 42,
                fractions=(0.7, 0.1, 0.2)) -> dict:
    """Shuffle a pair table and write ``train.jsonl`` / ``val.jsonl`` / ``test.jsonl``.

    Pairs generated from the same sentence share their prefix, so the split is made
    by ``sentence1`` rather than by row: every pair of one prefix lands in the same
    split and the validation / test margins are measured on unseen prefixes. Returns
    the number of rows per split.
    """
    if abs(sum(fractions) - 1.0) > 1e-9 or len(fractions) != 3:
        raise ValueError(f"fractions must be three numbers summing to 1, got {fractions}")
    out_dir = Path(out_dir)
    prefixes = pd.Series(df["sentence1"].unique()).sample(frac=1, random_state=seed).tolist()
    n = len(prefixes)
    n_train = int(fractions[0] * n)
    n_val = int(fractions[1] * n)
    where = {}
    for i, p in enumerate(prefixes):
        where[p] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    split = df["sentence1"].map(where)
    counts = {}
    for name in ("train", "val", "test"):
        part = df[split == name].sample(frac=1, random_state=seed).reset_index(drop=True)
        save_jsonl(part, out_dir / f"{name}.jsonl")
        counts[name] = len(part)
    return counts
