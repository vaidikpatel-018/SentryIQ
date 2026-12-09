<div align="center">
  <img src="static/images/favicon.svg" alt="SentryIQ Logo" width="64" height="64" />
  <h1>SentryIQ</h1>
  <p><strong>Intelligent Fraud Detection System</strong></p>
  <p>
    An end-to-end machine learning application for credit card fraud detection, featuring single-transaction scoring,
    batch CSV analysis, historical dataset exploration, and interactive model evaluation.
  </p>

  <p>
    <a href="https://sentryiq.onrender.com"><strong>Live Demo</strong></a>
    &nbsp;·&nbsp;
    <a href="#installation--usage">Installation</a>
    &nbsp;·&nbsp;
    <a href="#machine-learning-methodology">Methodology</a>
    &nbsp;·&nbsp;
    <a href="#system-architecture">Architecture</a>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.13.2-101113?style=flat-square&labelColor=181A1D&color=A8E6CF" alt="Python 3.13.2" />
    <img src="https://img.shields.io/badge/Flask-3.1.3-101113?style=flat-square&labelColor=181A1D&color=A8E6CF" alt="Flask 3.1.3" />
    <img src="https://img.shields.io/badge/Scikit--learn-1.9.1-101113?style=flat-square&labelColor=181A1D&color=A8E6CF" alt="Scikit-learn 1.9.1" />
    <img src="https://img.shields.io/badge/Tests-11%20Passing-101113?style=flat-square&labelColor=181A1D&color=A8E6CF" alt="11 Tests Passing" />
    <a href="https://sentryiq.onrender.com"><img src="https://img.shields.io/badge/Deployed%20on-Render-101113?style=flat-square&labelColor=181A1D&color=A8E6CF" alt="Deployed on Render" /></a>
  </p>

  <p>
    <sub>
      Live deployment: <a href="https://sentryiq.onrender.com">https://sentryiq.onrender.com</a> —
      Hosted on Render's free tier; the first request after inactivity may take 30–60 seconds while the instance wakes up.
    </sub>
  </p>
</div>

---

## Project Overview

Payment fraud represents a small fraction of card volume (`0.1667%` after deduplication in this dataset), yet carries disproportionate financial and operational risk. Because fraud is heavily outnumbered by legitimate activity, naive classifiers can exceed `99.8%` overall accuracy while missing almost every fraudulent transaction.

**SentryIQ** addresses severe class imbalance with leak-free chronological validation, class-weighted modeling, validation-driven threshold tuning, and a clean web interface. Through the application, users can:

- Score individual card transactions using held-out test presets or custom inputs.
- Upload CSV batches for schema-validated fraud screening and export scored predictions.
- Explore historical transaction patterns across time of day and transaction amount brackets.
- Inspect model evaluation curves, confusion matrices, and global feature importance.

---

## Project Highlights

All figures below are sourced directly from [overview_stats.json](artifacts/overview_stats.json) and [evaluation_report.json](artifacts/evaluation_report.json):

| Metric | Value | Context |
| --- | --- | --- |
| **Original Dataset** | `284,807` transactions | 284,315 legitimate · 492 fraudulent |
| **Deduplicated Dataset** | `283,726` transactions | 1,081 exact duplicates removed (`0.1667%` fraud rate) |
| **Selected Model** | `Random Forest` | Validation-tuned decision threshold: `0.32` |
| **Test Precision** | `86.15%` | 56 true positives, 9 false positives on test split |
| **Test Recall** | `75.68%` | 56 of 74 fraudulent test cases detected |
| **Test F1-Score** | `80.58%` (`0.8058`) | Held-out evaluation on 56,746 transactions |
| **Test ROC-AUC** | `0.9296` | Ranking separability across thresholds |
| **Test Average Precision** | `0.8135` | Precision-recall summary under class imbalance |

---

## Key Features

- **Individual Transaction Scanner (`/scanner`)**: Score a single transaction using held-out test presets or custom feature values (`Time`, `Amount`, and collapsible `V1`–`V28` PCA components). Switching presets resets all 30 inputs, and unmodified presets display their ground-truth label while modified inputs explicitly report an unknown true class.
- **Batch CSV Analysis (`/batch`)**: Drag-and-drop or browse CSV uploads with a downloadable template (`data/sample_transactions.csv`), summary metrics, risk-tier distribution chart, top-100 flagged transactions table, and downloadable scored CSV results (`sentryiq_predictions.csv`).
- **Server-Side Input Validation**: Enforces required columns (`Time`, `V1`–`V28`, `Amount`), finite numeric values, and batch size/row limits (`5 MB` / `5,000` rows on Render; `25 MB` / `100,000` rows locally). Genuinely missing cells are median-imputed inside the pipeline, while malformed non-numeric values are rejected with clear error messages.
- **Risk Tier Classification**: Maps uncalibrated fraud scores against the active threshold (`0.32`) into `Low` (`< 0.16`), `Medium` (`0.16` to `< 0.32`), and `High` (`>= 0.32`) risk tiers.
- **Dataset Explorer (`/dataset`)**: Visualizes historical hourly transaction shares, fraud rates by amount bracket, and chronological train/validation/test split statistics.
- **Model Insights (`/insights`)**: Compares Logistic Regression and Random Forest across validation and held-out test splits with interactive ROC curves, Precision-Recall curves, confusion matrices, and top-12 global feature importance.
- **Dual Web Interfaces**: Primary lightweight Flask + Vanilla JS application ([web_app.py](web_app.py)) alongside a retained Streamlit dashboard ([app.py](app.py)).

---

## System Architecture

```mermaid
flowchart LR
    U[User Browser] --> FE[HTML / CSS / Vanilla JS + Plotly CDN]
    FE -->|Page Routes & API Calls| FL[Flask App: web_app.py]
    FL -->|Single JSON / CSV Bytes| VAL[Validation: src/prediction.py]
    VAL -->|30 Validated Features| PIPE[Scikit-learn Pipeline: sentryiq_model.joblib]
    PIPE -->|Impute & Scale| RF[Random Forest Classifier]
    RF -->|Uncalibrated Score & Risk Tier| FL
    ART[Artifacts: evaluation_report.json & overview_stats.json] --> FL
    FL -->|JSON Predictions / Scored CSV| FE
```

---

## Machine Learning Methodology

1. **Inspection & Deduplication ([src/data.py](src/data.py))**: Starting from `284,807` raw records (`0` missing values), `1,081` exact duplicate rows (including `19` fraudulent rows) are removed before splitting so identical records never leak across splits (`283,726` unique rows retained: `283,253` legitimate, `473` fraudulent).
2. **Chronological Split**: Remaining rows are ordered by elapsed `Time` and split 60% / 20% / 20% into:
   - **Train**: `170,235` rows (`342` fraud)
   - **Validation**: `56,745` rows (`57` fraud)
   - **Held-Out Test**: `56,746` rows (`74` fraud)
3. **Leak-Free Preprocessing ([src/preprocessing.py](src/preprocessing.py))**: A `ColumnTransformer` fitted strictly on the training split applies:
   - `Time` → `SimpleImputer(strategy="median")` → `CyclicalTimeEncoder` (24-hour `Time_sin` and `Time_cos`)
   - `Amount` → `SimpleImputer(strategy="median")` → `RobustScaler`
   - `V1`–`V28` → `SimpleImputer(strategy="median")` → `StandardScaler`
4. **Class-Weighted Training ([src/modeling.py](src/modeling.py))**:
   - **Logistic Regression**: `class_weight="balanced"`, `max_iter=1000`
   - **Random Forest**: `n_estimators=120`, `max_depth=16`, `min_samples_leaf=4`, `class_weight="balanced_subsample"`
5. **Validation Threshold Tuning & Model Selection**: For each classifier, the decision threshold is tuned on the **validation set** to maximize F1-score. Model selection is governed by **validation F1-score** (with validation Average Precision as tie-breaker), then evaluated once on the **untouched test set**.

> **Why Random Forest was selected:** Although Logistic Regression achieves higher ROC-AUC (`0.9816`) and recall (`85.14%`), it generates `214` false positives on the test set (`22.74%` precision). Random Forest achieves substantially higher precision (`86.15%`, only `9` false positives), F1-score (`0.8058` vs. `0.3590`), and Average Precision (`0.8135` vs. `0.7600`). Model outputs (`predict_proba`) are uncalibrated ranking scores rather than calibrated probabilities.

### Validation Split Metrics (Threshold Tuning & Model Selection)

| Model | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Average Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | `0.94` | `0.9958` | `0.1722` | `0.8246` | `0.2848` | `0.9751` | `0.7785` |
| **Random Forest (Selected)** | **`0.32`** | **`0.9997`** | **`0.9348`** | **`0.7544`** | **`0.8350`** | **`0.9454`** | **`0.7582`** |

### Held-Out Test Split Metrics (Untouched Final Evaluation)

| Model | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Average Precision | Confusion Matrix (`TN / FP / FN / TP`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Logistic Regression | `0.94` | `0.9960` | `0.2274` | `0.8514` | `0.3590` | `0.9816` | `0.7600` | `56,458 / 214 / 11 / 63` |
| **Random Forest (Selected)** | **`0.32`** | **`0.9995`** | **`0.8615`** | **`0.7568`** | **`0.8058`** | **`0.9296`** | **`0.8135`** | **`56,663 / 9 / 18 / 56`** |

---

## Technology Stack

| Layer | Technologies |
| --- | --- |
| **Machine Learning** | Python `3.13.2`, Scikit-learn `1.9.1`, SciPy `1.18.1`, Joblib `1.6.0` |
| **Data Processing** | Pandas `3.1.2`, NumPy `2.5.5` |
| **Backend** | Flask `3.1.3`, Werkzeug `3.1.9`, Gunicorn `27.0.1` |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript, Plotly (`2.35.2` CDN in Flask) |
| **Alternative Interface** | Streamlit `1.68.0`, Plotly `7.2.0` |
| **Testing** | Pytest `9.2.0` |
| **Deployment** | Render, GitHub |

---

## Installation & Usage

> The trained model bundle (`artifacts/sentryiq_model.joblib`) and evaluation artifacts are already committed in the repository. **The raw training dataset (`data/creditcard.csv`) is not required for running the web app or performing inference.**

### 1. Clone and create a virtual environment

**Windows (PowerShell):**

```powershell
git clone https://github.com/vaidikpatel-018/SentryIQ.git
cd SentryIQ
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
git clone https://github.com/vaidikpatel-018/SentryIQ.git
cd SentryIQ
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the Application

- **Flask Web Application (Primary):**

  ```bash
  python web_app.py
  ```

  Open `http://127.0.0.1:5000` in your browser.

- **Streamlit Dashboard (Alternative Interface):**

  ```bash
  streamlit run app.py
  ```

### 3. Run Automated Tests

```bash
pytest -v
```

### 4. Optional: Retrain Models from Scratch

To reproduce training and regenerate all artifacts:

1. Download `creditcard.csv` from the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it at `data/creditcard.csv` (excluded from Git via `.gitignore`; see [data/README.md](data/README.md)).
2. Run:

   ```bash
   python train.py
   ```

---

## Repository Structure

```text
SentryIQ/
├── .streamlit/
│   └── config.toml                 # Streamlit theme and upload configuration
├── artifacts/
│   ├── evaluation_report.json      # Validation & held-out test metrics and curves
│   ├── overview_stats.json         # Deduplicated historical dataset distributions
│   ├── sample_presets.json         # Held-out legitimate & suspicious test samples
│   └── sentryiq_model.joblib       # Trained Random Forest preprocessing + model bundle
├── data/
│   ├── README.md                   # Dataset provenance, schema, and license notes
│   └── sample_transactions.csv     # 10-row sample CSV for batch upload testing
├── src/
│   ├── data.py                     # Dataset loading, deduplication, chronological split
│   ├── modeling.py                 # Model training, threshold tuning, evaluation export
│   ├── prediction.py               # Input validation, risk tiering, batch/single scoring
│   ├── preprocessing.py            # CyclicalTimeEncoder & ColumnTransformer pipeline
│   └── ui.py                       # Shared Streamlit styling and Plotly chart helpers
├── static/
│   ├── css/styles.css              # Minimal Flask product stylesheet
│   ├── images/                     # SVG and ICO shield favicons
│   └── js/                         # Vanilla JS for scanner, batch upload, and charts
├── templates/                      # Jinja2 templates (base, index, scanner, batch, dataset, insights)
├── tests/
│   └── test_sentryiq.py            # Automated unit, validation, Flask, and deployment tests
├── .python-version                 # Python runtime pin (3.13.2)
├── app.py                          # Alternative Streamlit dashboard
├── pytest.ini                      # Pytest configuration
├── render.yaml                     # Render free web service blueprint
├── requirements-render.txt         # Minimal pinned production dependencies for Render
├── requirements.txt                # Full local development & Streamlit dependencies
├── train.py                        # End-to-end training & artifact generation entry point
└── web_app.py                      # Primary Flask & WSGI production entry point
```

---

## Deployment

SentryIQ is deployed on **Render** (`https://sentryiq.onrender.com`) using [render.yaml](render.yaml), [.python-version](.python-version), and [requirements-render.txt](requirements-render.txt):

- **Runtime**: Python `3.13.2`
- **Build Command**: `pip install -r requirements-render.txt`
- **Start Command**: `gunicorn --bind 0.0.0.0:$PORT --workers 1 --timeout 120 web_app:app`
- **Hosted Batch Limits**: `MAX_BATCH_MB=5` and `MAX_BATCH_ROWS=5000` (configured to operate reliably within Render's 512 MB free-tier memory limit; local execution retains `25 MB` and `100,000` rows).
- **Auto-Deploy & Cold Starts**: Automatically deploys from `main` on GitHub. On Render's free plan, instances spin down after inactivity and may take 30–60 seconds to respond on the first request.

---

## Limitations & Responsible Use

- **Historical Scope & Concept Drift**: Records cover 48 hours of European cardholder transactions from September 2013. Fraud tactics and transaction distributions change over time.
- **Anonymized Features**: `V1`–`V28` are PCA-transformed components without disclosed business meanings, limiting human-readable local explanations.
- **Uncalibrated Scores**: Pipeline outputs are uncalibrated ranking scores in `[0, 1]`, not calibrated posterior probabilities of fraud.
- **Classification Errors**: At threshold `0.32` on the held-out test set, the model produces `9` false positives (legitimate transactions flagged) and `18` false negatives (fraudulent transactions missed).
- **Educational Use Only**: SentryIQ is an educational machine learning demonstration, not a production banking or payment fraud screening service. **Do not upload confidential, regulated, or real customer financial data.**
- **Dataset Attribution & License**: Sourced from the Kaggle Credit Card Fraud Detection dataset (ULB Machine Learning Group & Worldline, September 2013), distributed under the **Database Contents License (DbCL) v1.0**.
