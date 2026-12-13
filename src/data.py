"""
Load and prepare the Hugging Face resume–job-description-fit dataset.

The dataset is cached under data/hf_cache so it is not re-downloaded every run.
Labels are encoded with a fixed LabelEncoder (No Fit=0, Potential Fit=1, Good Fit=2).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.preprocessing import LabelEncoder

from src.cleaning import clean_text
from src.config import (
    DATASET_CACHE_DIR,
    HF_DATASET_NAME,
    LABEL_TO_ID,
    LABELS,
    RANDOM_SEED,
)


def dataset_cache_dir() -> Path | None:
    """
    Where `datasets` keeps its copy of the data.

    RJF_DATASET_CACHE overrides the default data/hf_cache. On Windows, `datasets`
    builds a lock-file name that contains the whole cache path, so a project
    stored in a deep folder exceeds the 260-character path limit
    ("[WinError 206] The filename or extension is too long"). In that case None
    is returned and Hugging Face's own cache folder (in the user's home) is used.
    """
    override = os.environ.get("RJF_DATASET_CACHE")
    if override:
        return Path(override)
    # Lock path is roughly: <cache dir>\<cache dir with separators replaced>_<name>.lock
    estimated_lock_path = 2 * len(str(DATASET_CACHE_DIR)) + 120
    if sys.platform == "win32" and estimated_lock_path > 250:
        return None
    return DATASET_CACHE_DIR


def load_raw_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download (or load from local cache) the train and test splits.

    Returns
    -------
    train_df, test_df : pd.DataFrame
        Columns: resume_text, job_description_text, label
    """
    cache_dir = dataset_cache_dir()
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    where = cache_dir or "Hugging Face default cache (project path too long on Windows)"
    print(f"Loading dataset '{HF_DATASET_NAME}' (cache: {where}) ...")
    ds = load_dataset(HF_DATASET_NAME, cache_dir=str(cache_dir) if cache_dir else None)

    train_df = ds["train"].to_pandas()
    test_df = ds["test"].to_pandas()

    # Keep only the columns we need (defensive in case extras appear)
    cols = ["resume_text", "job_description_text", "label"]
    train_df = train_df[cols].copy()
    test_df = test_df[cols].copy()

    print(f"  Train: {len(train_df):,} rows | Test: {len(test_df):,} rows")
    return train_df, test_df


def encode_labels(
    train_labels: pd.Series,
    test_labels: pd.Series | None = None,
) -> tuple[np.ndarray, np.ndarray | None, LabelEncoder]:
    """
    Encode string labels to integers using a fixed order from config.LABELS:
    No Fit=0, Potential Fit=1, Good Fit=2.

    LabelEncoder normally sorts alphabetically; we override classes_ so the
    order stays fixed and never depends on the test set.
    """
    le = LabelEncoder()
    # Manually set classes_ to our desired order (sklearn sorts by default).
    le.classes_ = np.array(LABELS, dtype=object)

    y_train = np.array([LABEL_TO_ID[lbl] for lbl in train_labels], dtype=int)
    y_test = (
        np.array([LABEL_TO_ID[lbl] for lbl in test_labels], dtype=int)
        if test_labels is not None
        else None
    )
    return y_train, y_test, le


def prepare_data(
    clean: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, LabelEncoder]:
    """
    Full data-prep pipeline: load → (optional) clean → encode labels.

    Returns
    -------
    train_df, test_df : cleaned dataframes with text columns
    y_train, y_test   : integer label arrays
    label_encoder     : fitted LabelEncoder
    """
    train_df, test_df = load_raw_splits()

    if clean:
        print("Cleaning text (lowercase, whitespace, PII removal) ...")
        for df in (train_df, test_df):
            df["resume_text"] = df["resume_text"].map(clean_text)
            df["job_description_text"] = df["job_description_text"].map(clean_text)

    y_train, y_test, le = encode_labels(train_df["label"], test_df["label"])

    # Quick sanity check on label distribution
    print("Train label distribution:")
    for label in LABELS:
        count = int((train_df["label"] == label).sum())
        pct = 100.0 * count / len(train_df)
        print(f"  {label:15s}: {count:,} ({pct:.1f}%)")

    # Seed for any downstream sampling that uses this module
    np.random.seed(RANDOM_SEED)

    return train_df, test_df, y_train, y_test, le


def label_id_to_name(label_id: int) -> str:
    """Map integer id → human-readable label string."""
    return LABELS[label_id]


def label_name_to_id(name: str) -> int:
    """Map human-readable label string → integer id."""
    return LABEL_TO_ID[name]


# ---------------------------------------------------------------------------
# Allow: python -m src.data
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    train_df, test_df, y_train, y_test, le = prepare_data(clean=True)
    print("\nSample cleaned resume (first 200 chars):")
    print(train_df["resume_text"].iloc[0][:200])
    print("\nSample cleaned JD (first 200 chars):")
    print(train_df["job_description_text"].iloc[0][:200])
    print(f"\nLabel encoder classes: {list(le.classes_)}")
    print("Done.")
