# Dataset Documentation (`data/`)

## Source

- **File**: `creditcard.csv` (excluded from Git tracking via `.gitignore`)
- **Origin**: Kaggle Credit Card Fraud Detection dataset (originally collected by ULB Machine Learning Group and Worldline, September 2013 European cardholder transactions).
- **License**: Database Contents License (DbCL) v1.0 (as listed on Kaggle for the ULB Credit Card Fraud Detection dataset).

## Dataset Summary

- **Rows**: 284,807 transactions (283,726 unique rows after removing 1,081 exact duplicate records)
- **Columns**: 31 (`Time`, `V1`–`V28`, `Amount`, `Class`)
- **Missing values**: 0
- **Target (`Class`)**:
  - `0` = Legitimate (284,315 raw / 283,253 deduplicated)
  - `1` = Fraudulent (492 raw / 473 deduplicated)
  - **Fraud rate**: ~0.1727% raw (~0.1667% deduplicated)

## Feature Definitions

- **`Time`**: Seconds elapsed between each transaction and the first transaction in the dataset (range: `0.0` to `172,792.0`, ~48 hours).
- **`V1` – `V28`**: 28 numerical features resulting from Principal Component Analysis (PCA) dimensionality reduction applied by the dataset publishers to protect cardholder confidentiality. Their original business meanings are not disclosed.
- **`Amount`**: Transaction amount (range: `0.00` to `25,691.16`, median: `22.00`; currency not explicitly specified in the raw CSV, commonly noted as EUR for European cardholders).
- **`Class`**: Binary target (`1` for fraud, `0` for legitimate).

## Sample Template

- `sample_transactions.csv` contains a small set of representative rows (without the `Class` label) for testing the **Batch Analysis** CSV upload workflow in the SentryIQ dashboard.
