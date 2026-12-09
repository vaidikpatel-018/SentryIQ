"""Unit and integration tests for SentryIQ."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import FEATURE_COLS, TARGET_COL, chronological_split, inspect_and_deduplicate
from src.prediction import (
    assign_risk_tier,
    load_model_artifact,
    score_transactions,
    validate_transaction_dataframe,
)
from src.preprocessing import CyclicalTimeEncoder, build_preprocessor


def _make_sample_df(n_rows: int = 10, include_target: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = {col: rng.normal(0.0, 1.0, size=n_rows) for col in FEATURE_COLS}
    data["Time"] = np.linspace(0.0, 10000.0, n_rows)
    data["Amount"] = np.abs(rng.normal(50.0, 20.0, size=n_rows))
    if include_target:
        data[TARGET_COL] = [0] * (n_rows - 2) + [1, 1]
    return pd.DataFrame(data)


def test_cyclical_time_encoder_periodicity():
    encoder = CyclicalTimeEncoder()
    encoded = encoder.transform(np.array([[0.0], [86400.0], [43200.0]]))
    assert encoded.shape == (3, 2)
    assert np.allclose(encoded[0], encoded[1], atol=1e-6)
    assert np.allclose(encoded[2], [0.0, -1.0], atol=1e-6)


def test_preprocessor_handles_missing_values():
    df = _make_sample_df(20)
    df.loc[0, "V1"] = np.nan
    df.loc[3, "Amount"] = np.nan

    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(df)
    assert transformed.shape == (20, 31)
    assert not np.isnan(transformed).any()


def test_deduplication_and_chronological_split():
    df = _make_sample_df(20, include_target=True)
    df_with_dup = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)

    dedup_df, summary = inspect_and_deduplicate(df_with_dup)
    assert summary["duplicate_rows"] == 2
    assert len(dedup_df) == 20

    train_df, val_df, test_df = chronological_split(dedup_df, train_frac=0.6, val_frac=0.2)
    assert len(train_df) == 12
    assert len(val_df) == 4
    assert len(test_df) == 4
    assert train_df["Time"].max() <= val_df["Time"].min()
    assert val_df["Time"].max() <= test_df["Time"].min()


def test_validate_rejects_empty_and_missing_columns():
    with pytest.raises(ValueError, match="no rows"):
        validate_transaction_dataframe(pd.DataFrame(columns=FEATURE_COLS))

    incomplete = _make_sample_df(5).drop(columns=["V14", "Amount"])
    with pytest.raises(ValueError, match="Missing required feature columns"):
        validate_transaction_dataframe(incomplete)


def test_validate_rejects_non_numeric_and_inf():
    bad_df = _make_sample_df(3)
    bad_df["Amount"] = ["abc", "def", "ghi"]
    with pytest.raises(ValueError, match="no valid numeric values"):
        validate_transaction_dataframe(bad_df)

    inf_df = _make_sample_df(3)
    inf_df.loc[1, "V2"] = np.inf
    with pytest.raises(ValueError, match="infinite values"):
        validate_transaction_dataframe(inf_df)


def test_risk_tier_assignment():
    threshold = 0.60
    assert assign_risk_tier(0.10, threshold) == "Low"
    assert assign_risk_tier(0.30, threshold) == "Medium"
    assert assign_risk_tier(0.60, threshold) == "High"
    assert assign_risk_tier(0.95, threshold) == "High"


def test_batch_and_single_scoring_with_trained_artifact():
    model_path = Path("artifacts/sentryiq_model.joblib")
    sample_path = Path("data/sample_transactions.csv")
    if not model_path.exists() or not sample_path.exists():
        pytest.skip("Trained model artifact not generated yet.")

    artifact = load_model_artifact(model_path)
    sample_df = pd.read_csv(sample_path)
    scored = score_transactions(artifact, sample_df)

    assert len(scored) == len(sample_df)
    for col in ["fraud_score", "predicted_class", "prediction_label", "risk_level"]:
        assert col in scored.columns
    assert scored["fraud_score"].between(0.0, 1.0).all()
    assert set(scored["risk_level"]).issubset({"Low", "Medium", "High"})


def test_app_artifacts_and_render_imports():
    import app

    artifact = load_model_artifact("artifacts/sentryiq_model.joblib")
    report = app.load_json_artifact("evaluation_report.json")
    overview = app.load_json_artifact("overview_stats.json")
    presets = app.load_json_artifact("sample_presets.json")

    assert artifact["model_name"] in report["models"]
    assert overview["summary"]["dedup_rows"] > 0
    assert len(presets) >= 2
