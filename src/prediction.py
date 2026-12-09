"""Inference, input validation, and risk tiering for single and batch transactions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data import FEATURE_COLS

DEFAULT_MODEL_PATH = Path("artifacts/sentryiq_model.joblib")


def load_model_artifact(path: Path | str = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load the saved SentryIQ model bundle from disk."""
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path.resolve()}. Run 'python train.py' first."
        )
    return joblib.load(model_path)


def validate_transaction_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate uploaded batch DataFrame and coerce feature columns to numeric.

    Missing-value policy:
        Genuinely missing cells (``NaN``, ``None``, or empty/whitespace-only
        strings) are preserved as ``NaN`` so the model pipeline's median imputer
        can handle them. Malformed non-numeric values (e.g. ``"abc"``,
        ``"N/A_bad"``, booleans) are rejected with a descriptive ``ValueError``
        rather than being silently coerced to ``NaN``.
    """
    if df.empty:
        raise ValueError("Uploaded CSV contains no rows.")

    missing_cols = [col for col in FEATURE_COLS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required feature columns ({len(missing_cols)}): {', '.join(missing_cols[:8])}"
            + ("..." if len(missing_cols) > 8 else "")
        )

    validated = df[FEATURE_COLS].copy()
    for col in FEATURE_COLS:
        raw = validated[col]
        if pd.api.types.is_bool_dtype(raw):
            raise ValueError(
                f"Column '{col}' contains boolean values instead of numeric values."
            )

        if pd.api.types.is_numeric_dtype(raw):
            coerced = raw.astype(float)
        else:
            # Reject individual boolean entries inside object columns.
            bool_mask = raw.map(lambda v: isinstance(v, (bool, np.bool_)))
            if bool_mask.any():
                raise ValueError(
                    f"Column '{col}' contains boolean value(s) instead of numeric values."
                )

            # Treat empty/whitespace-only strings the same as genuinely missing cells.
            stripped_empty = raw.map(lambda v: isinstance(v, str) and v.strip() == "")
            missing_mask = raw.isna() | stripped_empty
            coerced = pd.to_numeric(raw.where(~missing_mask, np.nan), errors="coerce")

            malformed_mask = (~missing_mask) & coerced.isna()
            if malformed_mask.any():
                bad_count = int(malformed_mask.sum())
                samples = [repr(v) for v in raw[malformed_mask].head(3).tolist()]
                raise ValueError(
                    f"Column '{col}' contains {bad_count} malformed non-numeric value(s) "
                    f"(e.g. {', '.join(samples)}). Missing values are imputed, but "
                    f"non-numeric entries are not allowed."
                )

        if coerced.isna().all():
            raise ValueError(f"Column '{col}' contains no valid numeric values.")
        validated[col] = coerced

    if not np.isfinite(validated.fillna(0.0).to_numpy()).all():
        raise ValueError("Input contains infinite values (inf / -inf).")

    return validated


def assign_risk_tier(score: float, threshold: float) -> str:
    """Map model-estimated fraud score to Low, Medium, or High risk."""
    medium_cutoff = threshold * 0.5
    if score >= threshold:
        return "High"
    if score >= medium_cutoff:
        return "Medium"
    return "Low"


def score_transactions(artifact: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    """Run fraud scoring on validated transactions and append risk columns."""
    features_df = validate_transaction_dataframe(df)
    pipeline = artifact["pipeline"]
    threshold = float(artifact["threshold"])

    scores = pipeline.predict_proba(features_df)[:, 1]
    preds = (scores >= threshold).astype(int)
    risks = [assign_risk_tier(float(s), threshold) for s in scores]

    result = df.copy()
    result["fraud_score"] = np.round(scores, 6)
    result["predicted_class"] = preds
    result["prediction_label"] = np.where(preds == 1, "Fraudulent", "Legitimate")
    result["risk_level"] = risks
    return result
