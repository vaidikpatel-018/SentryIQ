"""Dataset loading, inspection, deduplication, and chronological splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

RAW_DATA_PATH = Path("data/creditcard.csv")
TARGET_COL = "Class"
TIME_COL = "Time"
AMOUNT_COL = "Amount"
PCA_COLS = [f"V{i}" for i in range(1, 29)]
FEATURE_COLS = [TIME_COL, *PCA_COLS, AMOUNT_COL]


def load_dataset(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the credit card transactions CSV and validate required columns."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path.resolve()}")

    df = pd.read_csv(csv_path)
    required = set(FEATURE_COLS + [TARGET_COL])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    return df


def inspect_and_deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Inspect dataset statistics and remove exact duplicate rows to prevent split leakage."""
    raw_rows = int(len(df))
    missing_values = int(df.isnull().sum().sum())
    dup_mask = df.duplicated(keep="first")
    duplicate_rows = int(dup_mask.sum())
    duplicate_fraud_rows = int(df.loc[dup_mask, TARGET_COL].sum())

    raw_fraud = int((df[TARGET_COL] == 1).sum())
    raw_legit = int((df[TARGET_COL] == 0).sum())

    dedup_df = df.drop_duplicates(keep="first").reset_index(drop=True)
    dedup_rows = int(len(dedup_df))
    dedup_fraud = int((dedup_df[TARGET_COL] == 1).sum())
    dedup_legit = int((dedup_df[TARGET_COL] == 0).sum())

    summary = {
        "raw_rows": raw_rows,
        "raw_legit": raw_legit,
        "raw_fraud": raw_fraud,
        "raw_fraud_rate": raw_fraud / raw_rows if raw_rows else 0.0,
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "duplicate_fraud_rows": duplicate_fraud_rows,
        "dedup_rows": dedup_rows,
        "dedup_legit": dedup_legit,
        "dedup_fraud": dedup_fraud,
        "dedup_fraud_rate": dedup_fraud / dedup_rows if dedup_rows else 0.0,
        "time_min": float(dedup_df[TIME_COL].min()),
        "time_max": float(dedup_df[TIME_COL].max()),
        "amount_min": float(dedup_df[AMOUNT_COL].min()),
        "amount_median": float(dedup_df[AMOUNT_COL].median()),
        "amount_mean": float(dedup_df[AMOUNT_COL].mean()),
        "amount_max": float(dedup_df[AMOUNT_COL].max()),
    }
    return dedup_df, summary


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split transactions chronologically by Time into train, validation, and test sets."""
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to less than 1.0")

    ordered = df.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_df = ordered.iloc[:train_end].reset_index(drop=True)
    val_df = ordered.iloc[train_end:val_end].reset_index(drop=True)
    test_df = ordered.iloc[val_end:].reset_index(drop=True)
    return train_df, val_df, test_df
