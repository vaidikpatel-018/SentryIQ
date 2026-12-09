"""Leak-free scikit-learn preprocessing transformers and pipeline builders."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.data import AMOUNT_COL, PCA_COLS, TIME_COL

SECONDS_PER_DAY = 86400.0


class CyclicalTimeEncoder(BaseEstimator, TransformerMixin):
    """Encode elapsed Time (seconds) into cyclical 24-hour sin/cos features.

    This avoids overfitting to monotonic Time ranges across chronological splits
    while remaining stateless and valid for arbitrary future timestamps.
    """

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "CyclicalTimeEncoder":
        arr = np.asarray(X)
        self.n_features_in_ = arr.shape[1] if arr.ndim == 2 else 1
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64).reshape(-1)
        angle = 2.0 * np.pi * (np.mod(arr, SECONDS_PER_DAY) / SECONDS_PER_DAY)
        return np.column_stack([np.sin(angle), np.cos(angle)])

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(["Time_sin", "Time_cos"], dtype=object)


def build_preprocessor() -> ColumnTransformer:
    """Build the ColumnTransformer fitted only on training data."""
    time_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("cyclical", CyclicalTimeEncoder()),
        ]
    )

    amount_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    pca_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("time", time_pipeline, [TIME_COL]),
            ("amount", amount_pipeline, [AMOUNT_COL]),
            ("pca", pca_pipeline, PCA_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_transformed_feature_names() -> list[str]:
    """Return ordered output feature names produced by build_preprocessor()."""
    return ["Time_sin", "Time_cos", AMOUNT_COL, *PCA_COLS]
