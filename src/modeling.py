"""Model training, threshold selection, evaluation, and comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.data import FEATURE_COLS, TARGET_COL
from src.preprocessing import build_preprocessor, get_transformed_feature_names

RANDOM_STATE = 42


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Construct candidate scikit-learn pipelines with class imbalance handling."""
    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    C=1.0,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=120,
                    max_depth=16,
                    min_samples_leaf=4,
                    class_weight="balanced_subsample",
                    n_jobs=1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    return {
        "Logistic Regression": lr_pipeline,
        "Random Forest": rf_pipeline,
    }


def select_optimal_threshold(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Select decision threshold on validation data maximizing F1-score."""
    best_threshold = 0.50
    best_f1 = -1.0

    for threshold in np.arange(0.10, 0.96, 0.02):
        preds = (y_scores >= threshold).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(round(threshold, 2))

    return best_threshold


def compute_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute genuine classification and ranking metrics."""
    y_pred = (y_scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_scores)),
        "average_precision": float(average_precision_score(y_true, y_scores)),
        "confusion_matrix": cm.tolist(),
    }


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 250) -> tuple[list[float], list[float]]:
    """Downsample curve arrays to keep serialized artifacts compact."""
    if len(x) <= max_points:
        return [float(v) for v in x], [float(v) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [float(x[i]) for i in idx], [float(y[i]) for i in idx]


def extract_curves(y_true: np.ndarray, y_scores: np.ndarray) -> dict[str, dict[str, list[float]]]:
    """Extract ROC and Precision-Recall curves for dashboard visualization."""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    precision, recall, _ = precision_recall_curve(y_true, y_scores)

    fpr_ds, tpr_ds = _downsample_curve(fpr, tpr)
    rec_ds, prec_ds = _downsample_curve(recall[::-1], precision[::-1])

    return {
        "roc": {"fpr": fpr_ds, "tpr": tpr_ds},
        "pr": {"recall": rec_ds, "precision": prec_ds},
    }


def extract_feature_importance(pipeline: Pipeline) -> list[dict[str, float | str]]:
    """Extract global feature importance (tree importance or absolute LR coefficients)."""
    clf = pipeline.named_steps["classifier"]
    names = get_transformed_feature_names()

    if hasattr(clf, "feature_importances_"):
        raw_imp = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        raw_imp = np.abs(np.asarray(clf.coef_[0], dtype=float))
    else:
        return []

    total = raw_imp.sum()
    norm_imp = raw_imp / total if total > 0 else raw_imp
    items = [
        {"feature": name, "importance": float(val)}
        for name, val in zip(names, norm_imp)
    ]
    items.sort(key=lambda d: d["importance"], reverse=True)
    return items


def train_and_evaluate(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Train candidate models, tune thresholds on validation, select winner, and evaluate on test."""
    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL].to_numpy()
    X_val, y_val = val_df[FEATURE_COLS], val_df[TARGET_COL].to_numpy()
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL].to_numpy()

    pipelines = build_candidate_pipelines()
    results: dict[str, Any] = {}

    for name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        val_scores = pipeline.predict_proba(X_val)[:, 1]
        opt_threshold = select_optimal_threshold(y_val, val_scores)
        val_metrics = compute_metrics(y_val, val_scores, opt_threshold)

        test_scores = pipeline.predict_proba(X_test)[:, 1]
        test_metrics = compute_metrics(y_test, test_scores, opt_threshold)
        test_curves = extract_curves(y_test, test_scores)
        feat_importance = extract_feature_importance(pipeline)

        results[name] = {
            "pipeline": pipeline,
            "threshold": opt_threshold,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "test_curves": test_curves,
            "feature_importance": feat_importance,
        }

    # Select best model on validation F1-score (at tuned threshold), breaking ties with validation PR-AUC
    best_model_name = max(
        results.keys(),
        key=lambda m: (
            results[m]["val_metrics"]["f1_score"],
            results[m]["val_metrics"]["average_precision"],
        ),
    )

    return {
        "best_model_name": best_model_name,
        "best_pipeline": results[best_model_name]["pipeline"],
        "best_threshold": results[best_model_name]["threshold"],
        "models": results,
    }
