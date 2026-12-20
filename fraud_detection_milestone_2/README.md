# Fraud Detection - EDA and Feature Engineering

## Overview

This project performs reproducible exploratory data analysis, data-quality
assessment, visualization, and feature engineering on the Kaggle
`kartik2112/fraud-detection` dataset.

## Dataset

- **Source:** [Kaggle Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection)
- **Original file:** `fraudTest.csv`
- **Format:** CSV
- **Original dimensions:** 555,719 rows x 23 columns
- **Domain:** Credit-card transactions
- **Purpose:** Understand transaction patterns associated with fraudulent activity.

The test split is used as a standalone dataset because it is large enough for
meaningful EDA while remaining practical to process. The original CSV is
included in this repository. The dataset is stored with Git LFS because it
exceeds GitHub's normal 100 MB file limit.

## Important Attributes

- `trans_date_trans_time`: transaction timestamp
- `cc_num`: card identifier
- `merchant`: merchant name
- `category`: transaction category
- `amt`: transaction amount
- `gender`: cardholder gender
- `city_pop`: population of the cardholder's city
- `lat` / `long`: cardholder coordinates
- `merch_lat` / `merch_long`: merchant coordinates
- `dob`: cardholder date of birth
- `is_fraud`: target label

## Repository Contents

- `fraud_detection_eda.py` - complete reproducible analysis script
- `fraudTest.csv` - original test split
- `fraudTest_processed.csv` - cleaned, privacy-reduced data with engineered features
- `eda_summary.txt` - dimensions, cleaning report, statistics, and observations
- `figures/` - generated EDA visualizations
- `requirements.txt` - Python dependencies

## Run Instructions

```powershell
python -m pip install -r requirements.txt
python fraud_detection_eda.py
```

The script reads `fraudTest.csv`, validates and cleans the data, creates
`fraudTest_processed.csv`, writes `eda_summary.txt`, and creates the figures.

## Methodology

### Data Quality and Cleaning

- Checked missing values, exact duplicates, invalid amounts, invalid
  coordinates, invalid target values, and date parsing failures.
- Standardized categorical text and removed the `fraud_` prefix from merchant
  names.
- Removed the redundant `Unnamed: 0` row index.
- Used 1.5 IQR fences to detect amount, population, and distance outliers.
- Retained outliers because unusually large amounts and populations can be
  meaningful fraud signals rather than clear data-entry errors.
- Removed invalid rows and exact duplicates if present, then revalidated the
  cleaned dataset.

### Exploratory Analysis

The script creates ten visualizations:

1. Fraud rate by category
2. Amount distribution by fraud label
3. Fraud rate by hour
4. Fraud rate by weekday
5. Fraud rate by amount range
6. Fraud rate by age group
7. Fraud rate by card-to-merchant distance range
8. Numeric correlation heatmap
9. Fraud rate by city population range
10. Fraud rate by online-category indicator

The summary also contains numerical and categorical descriptive statistics.

### Feature Engineering

The script creates 23 target-independent features:

| Feature | Logic and relevance |
|---|---|
| `transaction_hour` | Hour extracted from transaction timestamp. |
| `transaction_weekday` | Day name for weekly behavior. |
| `transaction_weekday_num` | Ordered weekday code. |
| `transaction_month` | Transaction month. |
| `transaction_day_of_month` | Day-of-month component. |
| `is_weekend` | Saturday/Sunday indicator. |
| `age` | Cardholder age at transaction time. |
| `age_group` | Meaningful age ranges. |
| `merchant_frequency` | Dataset frequency of each merchant. |
| `category_frequency` | Dataset frequency of each category. |
| `card_transaction_count` | Transactions observed for each card. |
| `card_mean_amount` | Mean amount observed for each card. |
| `card_amount_deviation` | Transaction amount minus card mean amount. |
| `card_unique_merchants` | Distinct merchant count for each card. |
| `distance_km` | Haversine distance from cardholder to merchant. |
| `distance_bin` | Meaningful distance ranges. |
| `amount_bin` | Meaningful amount ranges. |
| `is_large_amount` | Amount at least 500. |
| `is_small_amount` | Amount at most 10. |
| `city_pop_bin` | Meaningful population ranges. |
| `is_high_population_city` | Population at least 100,000. |
| `is_online_category` | `shopping_net` or `misc_net` indicator. |
| `is_high_distance` | Distance at least 100 km. |

No engineered feature uses `is_fraud`. Card-level and frequency aggregates
should be learned only from training data in a predictive workflow to avoid
transductive leakage.

## Key Findings

Exact generated values are stored in `eda_summary.txt`. The principal findings
are:

1. The test split is large and structurally complete.
2. Fraud is extremely rare and the target is severely imbalanced.
3. Fraudulent transactions have a different amount distribution.
4. Fraud rates vary materially across categories.
5. Online categories have a distinct fraud profile.
6. Fraud rates vary across hours and weekdays.
7. Age groups show differing fraud rates.
8. Card-to-merchant distance differs between fraud labels.
9. City population ranges show differing fraud rates.
10. Amount, population, and distance outliers are meaningful and retained.

## Assumptions and Limitations

- `fraudTest.csv` is analyzed as a standalone test split.
- The dataset is synthetic and does not prove real-world causation.
- `age` is calculated from the transaction timestamp and date of birth.
- Haversine distance uses the supplied approximate coordinates.
- Direct identifiers and PII are excluded from the processed CSV after deriving
  age and distance features.
- Frequency and card aggregates should be recalculated from training data in
  a predictive workflow.

## Final Dimensions

The original test split has 555,719 rows and 23 columns. The processed dataset
contains 555,719 rows and 30 columns: 7 retained base fields plus 23 engineered
features. Exact generated dimensions and validation results are recorded in
`eda_summary.txt`.
