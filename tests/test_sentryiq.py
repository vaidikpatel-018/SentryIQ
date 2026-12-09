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
    with pytest.raises(ValueError, match="malformed non-numeric value"):
        validate_transaction_dataframe(bad_df)

    inf_df = _make_sample_df(3)
    inf_df.loc[1, "V2"] = np.inf
    with pytest.raises(ValueError, match="infinite values"):
        validate_transaction_dataframe(inf_df)


def test_validate_rejects_mixed_valid_invalid_numeric_and_preserves_missing():
    mixed_df = _make_sample_df(4)
    mixed_df["Amount"] = [10.5, "invalid_num", 25.0, np.nan]
    with pytest.raises(ValueError, match="Column 'Amount'.*malformed non-numeric"):
        validate_transaction_dataframe(mixed_df)

    mixed_pca_df = _make_sample_df(3)
    mixed_pca_df["V1"] = ["1.25", "bad", "-0.5"]
    with pytest.raises(ValueError, match="Column 'V1'.*malformed non-numeric"):
        validate_transaction_dataframe(mixed_pca_df)

    # Genuinely missing values (NaN / empty string) are preserved for median imputation.
    missing_df = _make_sample_df(4)
    missing_df["Amount"] = [10.5, np.nan, "", 40.0]
    validated = validate_transaction_dataframe(missing_df)
    assert validated["Amount"].isna().tolist() == [False, True, True, False]
    assert validated["Amount"].iloc[0] == pytest.approx(10.5)
    assert validated["Amount"].iloc[3] == pytest.approx(40.0)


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


def test_flask_pages_and_endpoints():
    import io
    from web_app import app, get_json_artifact

    client = app.test_client()

    for route in ["/", "/scanner", "/batch", "/dataset", "/insights", "/api/sample-csv"]:
        resp = client.get(route)
        assert resp.status_code == 200, f"Route {route} returned {resp.status_code}"

    presets = get_json_artifact("sample_presets.json")
    legit_preset = next(p for p in presets if p["true_class"] == 0)
    fraud_preset = next(p for p in presets if p["true_class"] == 1)

    resp_legit = client.post("/api/predict", json={"features": legit_preset["features"]})
    assert resp_legit.status_code == 200
    assert resp_legit.get_json()["prediction_label"] == "Legitimate"

    resp_fraud = client.post("/api/predict", json={"features": fraud_preset["features"]})
    assert resp_fraud.status_code == 200
    assert resp_fraud.get_json()["prediction_label"] == "Fraudulent"

    bad_features = dict(legit_preset["features"])
    bad_features["Amount"] = "not-a-number"
    resp_bad = client.post("/api/predict", json={"features": bad_features})
    assert resp_bad.status_code == 400
    assert "error" in resp_bad.get_json()

    sample_path = Path("data/sample_transactions.csv")
    if sample_path.exists():
        resp_batch = client.post(
            "/api/batch",
            data={"file": (io.BytesIO(sample_path.read_bytes()), "sample.csv")},
            content_type="multipart/form-data",
        )
        assert resp_batch.status_code == 200
        batch_data = resp_batch.get_json()
        assert batch_data["summary"]["total"] == 10
        assert batch_data["summary"]["flagged"] == 3
        assert len(batch_data["flagged_rows"]) == 3
        assert "fraud_score" in batch_data["csv_content"]

        batch_html = client.get("/batch").get_data(as_text=True)
        dropzone_end = batch_html.index("</div>", batch_html.index('id="dropzone"'))
        input_pos = batch_html.index('id="batch-file-input"')
        assert input_pos > dropzone_end, "File input must not be nested inside #dropzone"
        assert 'id="batch-clear-btn"' in batch_html
        assert 'id="batch-status"' in batch_html
        assert 'id="batch-submit-btn"' in batch_html

        bad_df = pd.read_csv(sample_path).head(3)
        bad_df["Amount"] = bad_df["Amount"].astype(object)
        bad_df.loc[1, "Amount"] = "malformed"
        bad_csv = bad_df.to_csv(index=False).encode("utf-8")
        resp_bad_batch = client.post(
            "/api/batch",
            data={"file": (io.BytesIO(bad_csv), "bad.csv")},
            content_type="multipart/form-data",
        )
        assert resp_bad_batch.status_code == 400
        assert "malformed non-numeric" in resp_bad_batch.get_json()["error"]


def test_render_deployment_configuration(monkeypatch, tmp_path):
    import src.data as data_mod
    import web_app

    # 1. requirements-render.txt contains pinned runtime deps and excludes dev/Streamlit deps
    req_render = Path("requirements-render.txt").read_text(encoding="utf-8")
    for pkg in ["Flask==", "gunicorn==", "joblib==", "numpy==", "pandas==", "scikit-learn=="]:
        assert pkg in req_render
    for excluded in ["streamlit", "pytest", "plotly", "pyarrow"]:
        assert excluded not in req_render.lower()

    # 2. Python version and Render configuration
    assert Path(".python-version").read_text(encoding="utf-8").strip() == "3.13.2"
    render_yaml = Path("render.yaml").read_text(encoding="utf-8")
    assert "pip install -r requirements-render.txt" in render_yaml
    assert "gunicorn --bind 0.0.0.0:$PORT --workers 1 --timeout 120 web_app:app" in render_yaml

    # 3. Valid WSGI entry point
    assert callable(web_app.app)
    assert hasattr(web_app.app, "wsgi_app")

    # 4. Local vs hosted batch limit resolution and frontend rendering
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.delenv("MAX_BATCH_MB", raising=False)
    monkeypatch.delenv("MAX_BATCH_ROWS", raising=False)
    assert web_app.resolve_batch_limits() == (25, 100_000)

    monkeypatch.setenv("RENDER", "true")
    hosted_app = web_app.create_app()
    assert hosted_app.config["MAX_BATCH_MB"] == 5
    assert hosted_app.config["MAX_BATCH_ROWS"] == 5_000
    assert hosted_app.config["MAX_CONTENT_LENGTH"] == 5 * 1024 * 1024

    hosted_client = hosted_app.test_client()
    hosted_html = hosted_client.get("/batch").get_data(as_text=True)
    assert 'data-max-batch-mb="5"' in hosted_html
    assert 'data-max-batch-rows="5000"' in hosted_html
    assert "Maximum 5 MB and 5,000 rows" in hosted_html
    assert "Do not upload confidential" in hosted_html

    # 5. Raw training dataset is not required for serving/inference
    monkeypatch.setattr(data_mod, "RAW_DATA_PATH", tmp_path / "nonexistent_creditcard.csv")
    assert hosted_client.get("/").status_code == 200
    presets = web_app.get_json_artifact("sample_presets.json")
    resp = hosted_client.post("/api/predict", json={"features": presets[0]["features"]})
    assert resp.status_code == 200
