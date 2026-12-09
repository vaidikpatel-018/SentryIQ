# SentryIQ — Intelligent Financial Fraud Detection

SentryIQ is an end-to-end machine learning system and financial intelligence dashboard for detecting fraudulent credit card transactions under severe class imbalance.

## Problem Statement

Payment fraud represents a tiny fraction of total card volume (~0.17% in this dataset), yet carries disproportionate financial and operational risk. Naive classifiers can achieve >99.8% accuracy by predicting every transaction as legitimate while catching zero fraud. SentryIQ addresses this by combining leak-free chronological validation, class-weighted modeling, validation-driven threshold tuning, and an interactive analyst dashboard.

## Features

- **Overview Dashboard**: Genuine dataset statistics (total, legitimate, and fraudulent counts, fraud rate), hourly transaction share comparison, and fraud rate by amount bracket.
- **Analyze Transaction**: Interactive single-transaction scoring with held-out test presets (legitimate & suspicious), uncalibrated fraud score, `Low` / `Medium` / `High` risk tiering, and active decision threshold display.
- **Batch Analysis**: CSV upload with schema and numeric validation, downloadable sample CSV template, risk distribution chart, flagged transactions table, and downloadable scored CSV results.
- **Model Performance**: Side-by-side comparison of Logistic Regression vs. Random Forest on untouched test data, ROC and Precision-Recall curves, confusion matrix heatmap, global feature importance, and documented limitations.

## Technology Stack

- **Language**: Python 3.13
- **Data & ML**: Pandas, NumPy, Scikit-learn, Joblib
- **Visualization & UI**: Streamlit, Plotly
- **Testing**: Pytest

## Dataset Source & Limitations

- **Source**: Kaggle Credit Card Fraud Detection dataset (originally published by the ULB Machine Learning Group & Worldline; September 2013 European cardholder transactions over ~48 hours).
- **License**: Database Contents License (DbCL) v1.0.
- **Dimensions**: 284,807 raw transactions, 31 columns (`Time`, `V1`–`V28`, `Amount`, `Class`), 0 missing values.
- **Duplicates**: 1,081 exact duplicate rows (including 19 fraudulent rows) were identified and removed prior to splitting (`283,726` unique rows retained; `283,253` legitimate, `473` fraudulent, `0.1667%` fraud rate).
- **Exclusion from Git**: `data/creditcard.csv` is excluded via `.gitignore`. See [data/README.md](data/README.md) for details.
- **Limitations**:
  - `V1`–`V28` are anonymized PCA components without disclosed business meanings.
  - The 48-hour historical window from 2013 does not capture modern concept drift.
  - Predicted scores (`predict_proba`) are uncalibrated ranking scores, not calibrated posterior probabilities.

## Machine Learning Methodology

1. **Deduplication & Chronological Split**: Exact duplicates are removed first so identical rows never leak across splits. Remaining rows are ordered by `Time` and split 60% / 20% / 20% into Train (`170,235` rows, `342` fraud), Validation (`56,745` rows, `57` fraud), and Test (`56,746` rows, `74` fraud).
2. **Leak-Free Preprocessing (`ColumnTransformer`)**: Fitted strictly on training data:
   - `Time` → `SimpleImputer(median)` → `CyclicalTimeEncoder` (`Time_sin`, `Time_cos` over 24h period) to prevent overfitting to monotonic split timestamps.
   - `Amount` → `SimpleImputer(median)` → `RobustScaler` to handle heavy right-skewed amounts (`0.00` to `25,691.16`).
   - `V1`–`V28` → `SimpleImputer(median)` → `StandardScaler`.
3. **Class Imbalance & Candidate Models**:
   - **Logistic Regression**: `class_weight="balanced"`, `max_iter=1000`.
   - **Random Forest Classifier**: `n_estimators=120`, `max_depth=16`, `min_samples_leaf=4`, `class_weight="balanced_subsample"`.
4. **Threshold Tuning & Model Selection**: For each model, the decision threshold is tuned on the **validation set** to maximize F1-score. The winning model is selected by **validation F1-score** (with validation PR-AUC as tie-breaker), then evaluated once on the **untouched test set**.

## Actual Model Performance (Untouched Test Set)

| Model | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC (Avg Precision) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.94 | 0.9960 | 0.2274 | 0.8514 | 0.3590 | 0.9816 | 0.7600 |
| **Random Forest (Selected)** | **0.32** | **0.9995** | **0.8615** | **0.7568** | **0.8058** | **0.9296** | **0.8135** |

**Why Random Forest was selected**: While Logistic Regression achieves slightly higher ROC-AUC and recall, it generates many false positives (precision `22.74%`) at its validation-tuned threshold. Random Forest achieves substantially higher precision (`86.15%`), F1-score (`0.8058`), and PR-AUC (`0.8135`) on imbalanced fraud detection.

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Training

Ensure `data/creditcard.csv` is present, then run:

```powershell
python train.py
```

This generates the fitted pipeline (`artifacts/sentryiq_model.joblib`), evaluation metrics (`artifacts/evaluation_report.json`), overview statistics (`artifacts/overview_stats.json`), sample presets (`artifacts/sample_presets.json`), and batch template (`data/sample_transactions.csv`).

## Launch Application

### Flask Web Application (Primary)

```powershell
python web_app.py
```

Open `http://127.0.0.1:5000` in your browser.

### Streamlit Dashboard (Alternative Interface)

```powershell
streamlit run app.py
```

## Render Deployment (Free Python Web Service)

SentryIQ is configured for Render's 512 MB free tier using [requirements-render.txt](requirements-render.txt), [.python-version](.python-version), and [render.yaml](render.yaml). The raw training dataset (`data/creditcard.csv`) is not required for deployment or inference.

- **Runtime**: Python `3.13.2` (matches the local model artifact environment for `scikit-learn==1.9.1`, `numpy==2.5.5`, `pandas==3.1.2`, and `joblib==1.6.0`)
- **Build Command**: `pip install -r requirements-render.txt`
- **Start Command**: `gunicorn --bind 0.0.0.0:$PORT --workers 1 --timeout 120 web_app:app`
- **Environment Variables**:
  - `PYTHON_VERSION=3.13.2`
  - `MAX_BATCH_MB=5` (conservative hosted limit for 512 MB RAM; local default remains 25 MB)
  - `MAX_BATCH_ROWS=5000` (conservative hosted limit for 512 MB RAM; local default remains 100,000 rows)

> **Educational Demonstration Notice:** Hosted deployments use historical 2013 transaction data and precomputed artifacts. Do not upload confidential or live production financial data.

## Run Tests

```powershell
pytest -v
```

## Project Structure

```text
SentryIQ/
├── .streamlit/
│   └── config.toml
├── artifacts/
│   ├── evaluation_report.json
│   ├── overview_stats.json
│   ├── sample_presets.json
│   └── sentryiq_model.joblib
├── data/
│   ├── README.md
│   ├── creditcard.csv          # Excluded from Git
│   └── sample_transactions.csv
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── modeling.py
│   ├── prediction.py
│   └── preprocessing.py
├── tests/
│   └── test_sentryiq.py
├── .gitignore
├── app.py
├── README.md
├── requirements.txt
└── train.py
```

## Future Improvements

- Probability calibration (isotonic or Platt scaling) on the validation set so fraud scores represent calibrated risk probabilities.
- Cost-sensitive threshold optimization incorporating investigation cost vs. chargeback loss.
- Drift monitoring for feature distributions and fraud rate over rolling time windows.
