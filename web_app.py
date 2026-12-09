"""SentryIQ — Minimal Flask Web Application."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge

from src.data import FEATURE_COLS, PCA_COLS
from src.prediction import load_model_artifact, score_transactions

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
SAMPLE_CSV_PATH = BASE_DIR / "data" / "sample_transactions.csv"
DEFAULT_LOCAL_BATCH_MB = 25
DEFAULT_LOCAL_BATCH_ROWS = 100_000
DEFAULT_HOSTED_BATCH_MB = 5
DEFAULT_HOSTED_BATCH_ROWS = 5_000


def _parse_positive_int(raw: str | None, default: int) -> int:
    """Parse a positive integer environment variable or fall back to default."""
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
        return val if val > 0 else default
    except ValueError:
        return default


def resolve_batch_limits() -> tuple[int, int]:
    """Return (max_batch_mb, max_batch_rows) using hosted or local defaults."""
    is_hosted = os.environ.get("RENDER", "").strip().lower() == "true"
    default_mb = DEFAULT_HOSTED_BATCH_MB if is_hosted else DEFAULT_LOCAL_BATCH_MB
    default_rows = DEFAULT_HOSTED_BATCH_ROWS if is_hosted else DEFAULT_LOCAL_BATCH_ROWS

    max_mb = _parse_positive_int(os.environ.get("MAX_BATCH_MB"), default_mb)
    max_rows = _parse_positive_int(os.environ.get("MAX_BATCH_ROWS"), default_rows)
    return max_mb, max_rows

_ARTIFACT_CACHE: dict[str, Any] | None = None
_JSON_CACHE: dict[str, Any] = {}


def get_model_artifact() -> dict[str, Any]:
    """Load and cache the trained SentryIQ model artifact once per process."""
    global _ARTIFACT_CACHE
    if _ARTIFACT_CACHE is None:
        _ARTIFACT_CACHE = load_model_artifact(ARTIFACTS_DIR / "sentryiq_model.joblib")
    return _ARTIFACT_CACHE


def get_json_artifact(filename: str) -> Any:
    """Load and cache a JSON artifact from artifacts/."""
    if filename not in _JSON_CACHE:
        path = ARTIFACTS_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing artifact {path.name}. Run 'python train.py' first.")
        with open(path, "r", encoding="utf-8") as f:
            _JSON_CACHE[filename] = json.load(f)
    return _JSON_CACHE[filename]


def create_app() -> Flask:
    """Create and configure the SentryIQ Flask application."""
    max_batch_mb, max_batch_rows = resolve_batch_limits()
    max_batch_bytes = max_batch_mb * 1024 * 1024

    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = max_batch_bytes
    app.config["MAX_BATCH_MB"] = max_batch_mb
    app.config["MAX_BATCH_ROWS"] = max_batch_rows

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err: RequestEntityTooLarge):
        return (
            jsonify({"error": f"Uploaded file exceeds the {max_batch_mb} MB limit."}),
            413,
        )

    @app.get("/")
    def home() -> str:
        overview = get_json_artifact("overview_stats.json")
        report = get_json_artifact("evaluation_report.json")
        selected_model = report["selected_model"]
        test_metrics = report["models"][selected_model]["test_metrics"]
        summary = overview["summary"]

        hero_stats = [
            {
                "label": "Historical Transactions",
                "value": f"{summary['dedup_rows']:,}",
                "note": "Deduplicated 2013 cardholder records",
            },
            {
                "label": "Selected Model",
                "value": selected_model,
                "note": f"Threshold {float(report['selected_threshold']):.2f}",
            },
            {
                "label": "Test F1-Score",
                "value": f"{test_metrics['f1_score']:.4f}",
                "note": f"Precision {test_metrics['precision'] * 100:.1f}% · Recall {test_metrics['recall'] * 100:.1f}%",
            },
        ]
        return render_template("index.html", active_page="home", hero_stats=hero_stats)

    @app.get("/scanner")
    def scanner() -> str:
        artifact = get_model_artifact()
        presets = get_json_artifact("sample_presets.json")
        return render_template(
            "scanner.html",
            active_page="scanner",
            presets=presets,
            pca_cols=PCA_COLS,
            model_name=str(artifact["model_name"]),
            threshold=float(artifact["threshold"]),
        )

    @app.get("/batch")
    def batch() -> str:
        return render_template(
            "batch.html",
            active_page="batch",
            max_batch_mb=max_batch_mb,
            max_batch_rows=max_batch_rows,
            has_sample_csv=SAMPLE_CSV_PATH.exists(),
        )

    @app.get("/dataset")
    def dataset() -> str:
        overview = get_json_artifact("overview_stats.json")
        report = get_json_artifact("evaluation_report.json")
        return render_template(
            "dataset.html",
            active_page="dataset",
            overview=overview,
            splits=report["splits"],
        )

    @app.get("/insights")
    def insights() -> str:
        report = get_json_artifact("evaluation_report.json")
        selected_name = report["selected_model"]
        selected_info = report["models"][selected_name]
        return render_template(
            "insights.html",
            active_page="insights",
            report=report,
            selected_name=selected_name,
            selected_info=selected_info,
        )

    @app.get("/api/sample-csv")
    def download_sample_csv() -> Response:
        if not SAMPLE_CSV_PATH.exists():
            return jsonify({"error": "Sample CSV template is not available."}), 404
        return send_file(
            SAMPLE_CSV_PATH,
            mimetype="text/csv",
            as_attachment=True,
            download_name="sentryiq_sample_transactions.csv",
        )

    @app.post("/api/predict")
    def api_predict() -> tuple[Response, int] | Response:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400

        features = payload.get("features")
        if not isinstance(features, dict):
            return jsonify({"error": "Missing 'features' object in request body."}), 400

        missing = [col for col in FEATURE_COLS if col not in features]
        if missing:
            return (
                jsonify({"error": f"Missing required features: {', '.join(missing[:6])}"}),
                400,
            )

        row: dict[str, Any] = {}
        for col in FEATURE_COLS:
            val = features[col]
            if val is None or (isinstance(val, str) and val.strip() == ""):
                return jsonify({"error": f"Feature '{col}' must not be empty."}), 400
            if isinstance(val, bool):
                return jsonify({"error": f"Feature '{col}' must be a numeric value."}), 400
            row[col] = val

        try:
            artifact = get_model_artifact()
            tx_df = pd.DataFrame([row])[FEATURE_COLS]
            scored = score_transactions(artifact, tx_df).iloc[0]
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            return jsonify({"error": "Unable to score transaction with the provided inputs."}), 400

        threshold = float(artifact["threshold"])
        return jsonify(
            {
                "prediction_label": str(scored["prediction_label"]),
                "predicted_class": int(scored["predicted_class"]),
                "risk_level": str(scored["risk_level"]),
                "fraud_score": float(scored["fraud_score"]),
                "threshold": threshold,
                "medium_cutoff": round(threshold * 0.5, 4),
                "model_name": str(artifact["model_name"]),
            }
        )

    @app.post("/api/batch")
    def api_batch() -> tuple[Response, int] | Response:
        if "file" not in request.files:
            return jsonify({"error": "No CSV file was uploaded."}), 400

        uploaded = request.files["file"]
        if not uploaded or not uploaded.filename:
            return jsonify({"error": "Please select a CSV file to upload."}), 400
        if not uploaded.filename.lower().endswith(".csv"):
            return jsonify({"error": "Only .csv files are supported."}), 400

        raw_bytes = uploaded.read()
        if not raw_bytes:
            return jsonify({"error": "Uploaded CSV file is empty."}), 400
        if len(raw_bytes) > max_batch_bytes:
            return jsonify({"error": f"Uploaded file exceeds the {max_batch_mb} MB limit."}), 413

        try:
            raw_df = pd.read_csv(io.BytesIO(raw_bytes))
        except Exception:
            return jsonify({"error": "Could not parse uploaded file as a valid CSV."}), 400

        if len(raw_df) > max_batch_rows:
            return (
                jsonify(
                    {
                        "error": (
                            f"Uploaded CSV has {len(raw_df):,} rows, exceeding the "
                            f"{max_batch_rows:,}-row batch limit."
                        )
                    }
                ),
                400,
            )

        try:
            artifact = get_model_artifact()
            scored_df = score_transactions(artifact, raw_df)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            return jsonify({"error": "Batch scoring failed due to invalid input data."}), 400

        total = int(len(scored_df))
        flagged = int((scored_df["predicted_class"] == 1).sum())
        high_cnt = int((scored_df["risk_level"] == "High").sum())
        med_cnt = int((scored_df["risk_level"] == "Medium").sum())
        low_cnt = int((scored_df["risk_level"] == "Low").sum())

        flagged_df = (
            scored_df[scored_df["predicted_class"] == 1]
            .sort_values("fraud_score", ascending=False)
            .head(100)
        )
        flagged_rows = [
            {
                "row_index": int(idx) + 1,
                "Time": float(row["Time"]) if pd.notna(row["Time"]) else None,
                "Amount": float(row["Amount"]) if pd.notna(row["Amount"]) else None,
                "fraud_score": float(row["fraud_score"]),
                "risk_level": str(row["risk_level"]),
                "prediction_label": str(row["prediction_label"]),
            }
            for idx, row in flagged_df.iterrows()
        ]

        return jsonify(
            {
                "summary": {
                    "total": total,
                    "flagged": flagged,
                    "high": high_cnt,
                    "medium": med_cnt,
                    "low": low_cnt,
                },
                "flagged_rows": flagged_rows,
                "csv_content": scored_df.to_csv(index=False),
            }
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
