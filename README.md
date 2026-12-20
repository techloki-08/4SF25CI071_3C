# Fraud Detection - Exploratory Data Analysis and Feature Engineering

## Overview

This repository contains a complete, reproducible EDA and feature-engineering
assignment for a real-world credit-card fraud dataset. The work is implemented
in `milestone_2.ipynb`, which follows the assignment's five required tasks:

1. Dataset selection and understanding
2. Data-quality assessment and cleaning
3. Univariate, bivariate, and multivariate EDA
4. Meaningful, target-independent feature engineering
5. Final analysis, validation, conclusions, and CSV export

## Dataset

- **Source:** [Kaggle Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection)
- **File used:** `fraudTest.csv`
- **Format:** CSV
- **Original dimensions:** 555,719 rows x 23 columns
- **Domain:** Credit-card transactions and fraud analytics
- **Purpose:** Identify transaction patterns associated with fraudulent activity.

The test split is analyzed as a standalone dataset. It contains transaction
timestamps, card identifiers, merchant/category fields, transaction amounts,
cardholder demographics and coordinates, merchant coordinates, and the
`is_fraud` target label.

The original CSV is approximately 150 MB, so it should be tracked with Git LFS
when pushed to GitHub.

## Repository Contents

- `milestone_2.ipynb` - complete 24-cell notebook with task headings and code
- `fraudTest.csv` - original dataset used by the notebook
- `fraud_detection_milestone_2/fraudTest_cleaned_engineered.csv` - processed
  privacy-reduced dataset with 23 engineered features
- `fraud_detection_milestone_2/README.md` - additional project documentation
- `requirements.txt` - Python dependencies

## Run Instructions

From the repository root:

```powershell
python -m pip install -r requirements.txt
```

Open `milestone_2.ipynb` in VS Code or Jupyter and run all cells in order.
The notebook downloads the dataset with `kagglehub` when `fraudTest.csv` is not
already present. It then:

- loads and inspects the dataset
- audits missing values, duplicates, invalid values, and outliers
- performs descriptive statistics and EDA visualizations
- creates and validates 23 engineered features
- exports the processed CSV

## Data Quality and Cleaning

- Audited missing values and exact duplicates
- Removed the redundant `Unnamed: 0` row index
- Parsed transaction timestamps and dates of birth
- Trimmed categorical text and standardized merchant names
- Checked negative amounts/populations, invalid coordinates, invalid fraud
  labels, and date parsing failures
- Removed invalid rows and exact duplicates if present
- Retained amount, population, and distance outliers because they can contain
  meaningful fraud signals rather than obvious data-entry errors

## Exploratory Analysis

The notebook performs:

- Univariate amount and categorical-frequency analysis
- Bivariate fraud-rate comparisons by category and amount
- Temporal fraud analysis by hour, weekday, and month
- Multivariate distance/amount and category/hour analysis
- Numeric correlation analysis

It documents 10 supported observations, including severe fraud imbalance,
category risk concentration, late-night fraud peaks, and amount differences
between fraudulent and legitimate transactions.

## Engineered Features

The notebook creates 23 target-independent features:

- Time: `transaction_hour`, `transaction_weekday`,
  `transaction_weekday_num`, `transaction_month`,
  `transaction_day_of_month`, `is_weekend`
- Age: `age`, `age_group`
- Aggregation: `merchant_frequency`, `category_frequency`,
  `card_transaction_count`, `card_mean_amount`,
  `card_amount_deviation`, `card_unique_merchants`
- Geographic: `distance_km`, `distance_bin`, `is_high_distance`
- Amount/population: `amount_bin`, `is_large_amount`, `is_small_amount`,
  `city_pop_bin`, `is_high_population_city`
- Domain: `is_online_category`

No engineered feature uses `is_fraud`. Card-level and frequency aggregates
should be learned from training data in a predictive workflow to avoid
transductive leakage.

## Final Dimensions and Validation

- Original: 555,719 rows x 23 columns
- Cleaned in-memory data: 555,719 rows x 22 columns
- Feature-engineered in-memory data: 555,719 rows x 45 columns
- Processed export: 555,719 rows x 30 columns
- Engineered features validated: 23
- Missing engineered values: 0

## Assumptions and Limitations

- The test split is analyzed as a standalone dataset.
- The dataset is synthetic; observed associations do not establish causation.
- `age` is calculated from transaction time and date of birth.
- Haversine distance uses approximate supplied coordinates.
- Direct identifiers and PII are excluded from the processed export.
- Frequency/card aggregates should be recalculated from training data for
  predictive modeling.

## Conclusion

The analysis shows that fraud is extremely rare and that fraud rates vary by
category, hour, weekday, amount, age, population, and distance. The engineered
features convert raw timestamps, coordinates, and card behavior into structured,
interpretable variables that improve the dataset's usefulness without target
leakage.
