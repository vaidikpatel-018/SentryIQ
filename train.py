"""Training entrypoint for SentryIQ fraud detection pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data import (
    AMOUNT_COL,
    FEATURE_COLS,
    RAW_DATA_PATH,
    TARGET_COL,
    TIME_COL,
    chronological_split,
    inspect_and_deduplicate,
    load_dataset,
)
from src.modeling import train_and_evaluate

ARTIFACTS_DIR = Path("artifacts")
DATA_DIR = Path("data")


def _build_overview_stats(df: pd.DataFrame, summary: dict[str, Any]) -> dict[str, Any]:
    """Precompute compact, genuine dataset distributions for the Overview dashboard."""
    legit = df[df[TARGET_COL] == 0]
    fraud = df[df[TARGET_COL] == 1]

    # Hourly distribution (0..23 hours modulo 24h)
    legit_hours = ((legit[TIME_COL] % 86400) // 3600).astype(int)
    fraud_hours = ((fraud[TIME_COL] % 86400) // 3600).astype(int)
    hours = list(range(24))
    legit_hour_counts = [int((legit_hours == h).sum()) for h in hours]
    fraud_hour_counts = [int((fraud_hours == h).sum()) for h in hours]

    # Amount brackets
    bins = [-0.01, 10, 50, 100, 250, 500, 1000, float("inf")]
    labels = ["0-10", "10-50", "50-100", "100-250", "250-500", "500-1000", "1000+"]
    legit_amt = pd.cut(legit[AMOUNT_COL], bins=bins, labels=labels).value_counts().reindex(labels, fill_value=0)
    fraud_amt = pd.cut(fraud[AMOUNT_COL], bins=bins, labels=labels).value_counts().reindex(labels, fill_value=0)

    return {
        "summary": summary,
        "hourly_distribution": {
            "hour": hours,
            "legitimate": legit_hour_counts,
            "fraudulent": fraud_hour_counts,
        },
        "amount_distribution": {
            "bracket": labels,
            "legitimate": [int(v) for v in legit_amt.values],
            "fraudulent": [int(v) for v in fraud_amt.values],
        },
    }


def _build_sample_files(test_df: pd.DataFrame) -> None:
    """Create sample_transactions.csv (template) and sample_presets.json from untouched test data."""
    legit_samples = test_df[test_df[TARGET_COL] == 0].head(5)
    fraud_samples = test_df[test_df[TARGET_COL] == 1].head(5)

    combined = pd.concat([legit_samples, fraud_samples], ignore_index=True)
    combined[FEATURE_COLS].to_csv(DATA_DIR / "sample_transactions.csv", index=False)

    presets: list[dict[str, Any]] = []
    for idx, row in legit_samples.head(3).iterrows():
        presets.append(
            {
                "label": f"Legitimate Sample #{len(presets) + 1} (Amount: {row[AMOUNT_COL]:.2f})",
                "true_class": 0,
                "features": {col: float(row[col]) for col in FEATURE_COLS},
            }
        )
    for idx, row in fraud_samples.head(3).iterrows():
        presets.append(
            {
                "label": f"Suspicious Sample #{len(presets) - 2} (Amount: {row[AMOUNT_COL]:.2f})",
                "true_class": 1,
                "features": {col: float(row[col]) for col in FEATURE_COLS},
            }
        )

    with open(ARTIFACTS_DIR / "sample_presets.json", "w", encoding="utf-8") as f:
        json.dump(presets, f, indent=2)


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    raw_df = load_dataset(RAW_DATA_PATH)
    dedup_df, summary = inspect_and_deduplicate(raw_df)
    print(
        f"Loaded {summary['raw_rows']:,} rows "
        f"({summary['duplicate_rows']:,} duplicates removed -> {summary['dedup_rows']:,} unique rows)."
    )

    train_df, val_df, test_df = chronological_split(dedup_df, train_frac=0.60, val_frac=0.20)
    split_info = {
        "train_rows": int(len(train_df)),
        "train_fraud": int((train_df[TARGET_COL] == 1).sum()),
        "val_rows": int(len(val_df)),
        "val_fraud": int((val_df[TARGET_COL] == 1).sum()),
        "test_rows": int(len(test_df)),
        "test_fraud": int((test_df[TARGET_COL] == 1).sum()),
    }
    print(
        f"Chronological split: Train={split_info['train_rows']:,} (fraud={split_info['train_fraud']}), "
        f"Val={split_info['val_rows']:,} (fraud={split_info['val_fraud']}), "
        f"Test={split_info['test_rows']:,} (fraud={split_info['test_fraud']})"
    )

    print("Training Logistic Regression and Random Forest models...")
    training_output = train_and_evaluate(train_df, val_df, test_df)
    best_name = training_output["best_model_name"]
    best_threshold = training_output["best_threshold"]
    print(f"Selected model: {best_name} (threshold={best_threshold:.2f})")

    model_bundle = {
        "model_name": best_name,
        "pipeline": training_output["best_pipeline"],
        "threshold": best_threshold,
        "feature_cols": FEATURE_COLS,
    }
    joblib.dump(model_bundle, ARTIFACTS_DIR / "sentryiq_model.joblib", compress=3)

    report = {
        "selected_model": best_name,
        "selected_threshold": best_threshold,
        "selection_criterion": "Highest validation F1-score at the validation-tuned decision threshold (with validation PR-AUC as tie-breaker).",
        "splits": split_info,
        "models": {
            name: {
                "threshold": res["threshold"],
                "val_metrics": res["val_metrics"],
                "test_metrics": res["test_metrics"],
                "test_curves": res["test_curves"],
                "feature_importance": res["feature_importance"],
            }
            for name, res in training_output["models"].items()
        },
    }
    with open(ARTIFACTS_DIR / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    overview_stats = _build_overview_stats(dedup_df, summary)
    with open(ARTIFACTS_DIR / "overview_stats.json", "w", encoding="utf-8") as f:
        json.dump(overview_stats, f, indent=2)

    _build_sample_files(test_df)

    for name, res in training_output["models"].items():
        tm = res["test_metrics"]
        print(
            f"  [{name}] Test -> Acc: {tm['accuracy']:.4f} | Prec: {tm['precision']:.4f} | "
            f"Rec: {tm['recall']:.4f} | F1: {tm['f1_score']:.4f} | "
            f"ROC-AUC: {tm['roc_auc']:.4f} | PR-AUC: {tm['average_precision']:.4f}"
        )


if __name__ == "__main__":
    main()
