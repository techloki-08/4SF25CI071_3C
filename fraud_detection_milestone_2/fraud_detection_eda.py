"""Reproducible EDA and feature engineering for the Kaggle fraud dataset."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "fraudTest.csv"
PROCESSED_PATH = BASE_DIR / "fraudTest_processed.csv"
SUMMARY_PATH = BASE_DIR / "eda_summary.txt"
FIGURES_DIR = BASE_DIR / "figures"

DTYPES = {
    "Unnamed: 0": "int64",
    "cc_num": "int64",
    "merchant": "string",
    "category": "string",
    "amt": "float64",
    "first": "string",
    "last": "string",
    "gender": "string",
    "street": "string",
    "city": "string",
    "state": "string",
    "zip": "int32",
    "lat": "float64",
    "long": "float64",
    "city_pop": "int64",
    "job": "string",
    "trans_num": "string",
    "unix_time": "int64",
    "merch_lat": "float64",
    "merch_long": "float64",
    "is_fraud": "int8",
}

ENGINEERED_FEATURES = [
    "transaction_hour",
    "transaction_weekday",
    "transaction_weekday_num",
    "transaction_month",
    "transaction_day_of_month",
    "is_weekend",
    "age",
    "age_group",
    "merchant_frequency",
    "category_frequency",
    "card_transaction_count",
    "card_mean_amount",
    "card_amount_deviation",
    "card_unique_merchants",
    "distance_km",
    "distance_bin",
    "amount_bin",
    "is_large_amount",
    "is_small_amount",
    "city_pop_bin",
    "is_high_population_city",
    "is_online_category",
    "is_high_distance",
]

PROCESSED_COLUMNS = [
    "trans_date_trans_time",
    "merchant",
    "category",
    "amt",
    "gender",
    "city_pop",
    "is_fraud",
    *ENGINEERED_FEATURES,
]


def iqr_outlier_count(series: pd.Series) -> int:
    """Count values outside the 1.5 IQR fences."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return int(((series < lower) | (series > upper)).sum())


def load_and_clean(path: Path) -> tuple[pd.DataFrame, dict]:
    """Load the CSV, validate fields, and report cleaning changes."""
    raw = pd.read_csv(path, dtype=DTYPES)
    report = {
        "original_shape": raw.shape,
        "original_missing": int(raw.isna().sum().sum()),
        "original_duplicates": int(raw.duplicated().sum()),
        "original_memory_mb": raw.memory_usage(deep=True).sum() / 1024**2,
        "outlier_counts": {
            "amt": iqr_outlier_count(raw["amt"]),
            "city_pop": iqr_outlier_count(raw["city_pop"]),
        },
    }

    df = raw.drop(columns=["Unnamed: 0"]).copy()
    df["trans_date_trans_time"] = pd.to_datetime(
        df["trans_date_trans_time"], errors="coerce"
    )
    df["dob"] = pd.to_datetime(df["dob"], errors="coerce")

    categorical_columns = [
        "merchant",
        "category",
        "first",
        "last",
        "gender",
        "street",
        "city",
        "state",
        "job",
        "trans_num",
    ]
    for column in categorical_columns:
        df[column] = df[column].astype("string").str.strip()
    df["merchant"] = df["merchant"].str.replace(r"^fraud_", "", regex=True)

    invalid = (
        (df["amt"] < 0)
        | (df["city_pop"] < 0)
        | (df["zip"] < 0)
        | (df["lat"].lt(-90) | df["lat"].gt(90))
        | (df["long"].lt(-180) | df["long"].gt(180))
        | (df["merch_lat"].lt(-90) | df["merch_lat"].gt(90))
        | (df["merch_long"].lt(-180) | df["merch_long"].gt(180))
        | ~df["is_fraud"].isin([0, 1])
        | df["trans_date_trans_time"].isna()
        | df["dob"].isna()
    )

    report["invalid_rows_removed"] = int(invalid.sum())
    df = df.loc[~invalid].copy()
    report["duplicate_rows_removed"] = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    report["cleaned_shape"] = df.shape
    report["cleaned_missing"] = int(df.isna().sum().sum())
    report["cleaned_memory_mb"] = df.memory_usage(deep=True).sum() / 1024**2
    return df, report


def haversine_km(
    lat1: pd.Series,
    lon1: pd.Series,
    lat2: pd.Series,
    lon2: pd.Series,
) -> pd.Series:
    """Vectorized great-circle distance between card and merchant coordinates."""
    lat1_r, lon1_r, lat2_r, lon2_r = np.radians([lat1, lon1, lat2, lon2])
    delta_lat = lat2_r - lat1_r
    delta_lon = lon2_r - lon1_r
    a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(delta_lon / 2) ** 2
    )
    return pd.Series(
        6371.0088 * 2 * np.arcsin(np.sqrt(a)),
        index=lat1.index,
        dtype="float64",
    )


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create target-independent, domain-relevant transaction features."""
    out = df.copy()
    transaction_time = out["trans_date_trans_time"]

    out["transaction_hour"] = transaction_time.dt.hour.astype("int8")
    out["transaction_weekday"] = transaction_time.dt.day_name()
    out["transaction_weekday_num"] = transaction_time.dt.day_of_week.astype(
        "int8"
    )
    out["transaction_month"] = transaction_time.dt.month.astype("int8")
    out["transaction_day_of_month"] = transaction_time.dt.day.astype("int8")
    out["is_weekend"] = (out["transaction_weekday_num"] >= 5).astype("int8")

    out["age"] = ((transaction_time - out["dob"]).dt.days / 365.2425).astype(
        "float64"
    )
    out["age_group"] = pd.cut(
        out["age"],
        bins=[0, 25, 35, 50, 65, 120],
        labels=["<=25", "26-35", "36-50", "51-65", "65+"],
        include_lowest=True,
    )

    out["merchant_frequency"] = out.groupby(
        "merchant", observed=True
    )["merchant"].transform("count")
    out["category_frequency"] = out.groupby(
        "category", observed=True
    )["category"].transform("count")
    out["card_transaction_count"] = out.groupby(
        "cc_num", observed=True
    )["cc_num"].transform("count")
    out["card_mean_amount"] = out.groupby(
        "cc_num", observed=True
    )["amt"].transform("mean")
    out["card_amount_deviation"] = out["amt"] - out["card_mean_amount"]
    out["card_unique_merchants"] = out.groupby(
        "cc_num", observed=True
    )["merchant"].transform("nunique")

    out["distance_km"] = haversine_km(
        out["lat"], out["long"], out["merch_lat"], out["merch_long"]
    )
    out["distance_bin"] = pd.cut(
        out["distance_km"],
        bins=[0, 10, 50, 100, 200, np.inf],
        labels=["<=10km", "10-50km", "50-100km", "100-200km", ">200km"],
        include_lowest=True,
    )

    out["amount_bin"] = pd.cut(
        out["amt"],
        bins=[0, 10, 50, 100, 500, np.inf],
        labels=["<=10", "10-50", "50-100", "100-500", ">500"],
        include_lowest=True,
    )
    out["is_large_amount"] = (out["amt"] >= 500).astype("int8")
    out["is_small_amount"] = (out["amt"] <= 10).astype("int8")

    out["city_pop_bin"] = pd.cut(
        out["city_pop"],
        bins=[0, 1_000, 10_000, 100_000, 1_000_000, np.inf],
        labels=["<=1k", "1k-10k", "10k-100k", "100k-1m", ">1m"],
        include_lowest=True,
    )
    out["is_high_population_city"] = (out["city_pop"] >= 100_000).astype("int8")
    out["is_online_category"] = out["category"].isin(
        ["shopping_net", "misc_net"]
    ).astype("int8")
    out["is_high_distance"] = (out["distance_km"] >= 100).astype("int8")

    return out


def validate_features(df: pd.DataFrame) -> dict:
    """Validate engineered feature values and missingness."""
    missing = [column for column in ENGINEERED_FEATURES if column not in df.columns]
    if missing:
        raise AssertionError(f"Missing engineered features: {missing}")
    if df[ENGINEERED_FEATURES].isna().sum().sum():
        raise AssertionError("Engineered features contain missing values")
    if not df["transaction_hour"].between(0, 23).all():
        raise AssertionError("transaction_hour contains invalid values")
    if not df["age"].between(0, 120).all():
        raise AssertionError("age contains invalid values")
    if (df["distance_km"] < 0).any():
        raise AssertionError("distance_km contains invalid values")
    binary_columns = [
        "is_weekend",
        "is_large_amount",
        "is_small_amount",
        "is_high_population_city",
        "is_online_category",
        "is_high_distance",
    ]
    if not df[binary_columns].isin([0, 1]).all().all():
        raise AssertionError("A binary engineered feature contains invalid values")
    return {
        "feature_count": len(ENGINEERED_FEATURES),
        "missing_engineered_values": int(
            df[ENGINEERED_FEATURES].isna().sum().sum()
        ),
        "final_shape": df.shape,
    }


def create_visualizations(df: pd.DataFrame) -> None:
    """Create univariate, bivariate, and multivariate EDA plots."""
    FIGURES_DIR.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    category_rates = (
        df.groupby("category", observed=True)["is_fraud"]
        .mean()
        .sort_values(ascending=False)
        * 100
    )
    fig, ax = plt.subplots(figsize=(11, 6))
    category_rates.plot(kind="bar", ax=ax)
    ax.set(
        title="Fraud Rate by Transaction Category",
        xlabel="Category",
        ylabel="Fraud Rate (%)",
    )
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_fraud_rate_by_category.png", dpi=150)
    plt.close(fig)

    sample = df.sample(n=min(250_000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(
        data=sample,
        x="amt",
        hue="is_fraud",
        bins=80,
        log_scale=(True, False),
        common_norm=False,
        stat="density",
        element="step",
        ax=ax,
    )
    ax.set(title="Amount Distribution by Fraud Label", xlabel="Amount (log scale)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_amount_distribution_by_fraud.png", dpi=150)
    plt.close(fig)

    fraud_by_hour = (
        df.groupby("transaction_hour", observed=True)["is_fraud"].mean() * 100
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    fraud_by_hour.plot(marker="o", ax=ax)
    ax.set(
        title="Fraud Rate by Hour of Day",
        xlabel="Hour",
        ylabel="Fraud Rate (%)",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_fraud_rate_by_hour.png", dpi=150)
    plt.close(fig)

    weekday_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    fraud_by_weekday = (
        df.groupby("transaction_weekday", observed=True)["is_fraud"].mean()
        .reindex(weekday_order)
        * 100
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    fraud_by_weekday.plot(kind="bar", ax=ax)
    ax.set(
        title="Fraud Rate by Weekday",
        xlabel="Weekday",
        ylabel="Fraud Rate (%)",
    )
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_fraud_rate_by_weekday.png", dpi=150)
    plt.close(fig)

    amount_rates = (
        df.groupby("amount_bin", observed=True)["is_fraud"].mean() * 100
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    amount_rates.plot(kind="bar", ax=ax)
    ax.set(
        title="Fraud Rate by Amount Range",
        xlabel="Amount Range",
        ylabel="Fraud Rate (%)",
    )
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_fraud_rate_by_amount_bin.png", dpi=150)
    plt.close(fig)

    age_rates = df.groupby("age_group", observed=True)["is_fraud"].mean() * 100
    fig, ax = plt.subplots(figsize=(10, 5))
    age_rates.plot(kind="bar", ax=ax)
    ax.set(
        title="Fraud Rate by Age Group",
        xlabel="Age Group",
        ylabel="Fraud Rate (%)",
    )
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_fraud_rate_by_age_group.png", dpi=150)
    plt.close(fig)

    distance_rates = (
        df.groupby("distance_bin", observed=True)["is_fraud"].mean() * 100
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    distance_rates.plot(kind="bar", ax=ax)
    ax.set(
        title="Fraud Rate by Distance Range",
        xlabel="Card-to-Merchant Distance",
        ylabel="Fraud Rate (%)",
    )
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_fraud_rate_by_distance_bin.png", dpi=150)
    plt.close(fig)

    numeric = df[
        [
            "amt",
            "city_pop",
            "age",
            "distance_km",
            "card_transaction_count",
            "card_mean_amount",
            "is_fraud",
        ]
    ].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(numeric, annot=True, fmt=".2f", cmap="vlag", ax=ax)
    ax.set(title="Numeric Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    population_rates = (
        df.groupby("city_pop_bin", observed=True)["is_fraud"].mean() * 100
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    population_rates.plot(kind="bar", ax=ax)
    ax.set(
        title="Fraud Rate by City Population Range",
        xlabel="City Population Range",
        ylabel="Fraud Rate (%)",
    )
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "09_fraud_rate_by_population_bin.png", dpi=150)
    plt.close(fig)

    online_rates = (
        df.groupby("is_online_category", observed=True)["is_fraud"].mean() * 100
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    online_rates.plot(kind="bar", ax=ax)
    ax.set(
        title="Fraud Rate by Online-Category Indicator",
        xlabel="Online Category (1 = shopping_net or misc_net)",
        ylabel="Fraud Rate (%)",
    )
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "10_fraud_rate_by_online_category.png", dpi=150)
    plt.close(fig)


def compute_observations(df: pd.DataFrame, report: dict) -> list[str]:
    """Generate ten data-supported observations."""
    fraud_count = int(df["is_fraud"].sum())
    fraud_rate = df["is_fraud"].mean() * 100
    fraud_median = df.loc[df["is_fraud"] == 1, "amt"].median()
    legit_median = df.loc[df["is_fraud"] == 0, "amt"].median()
    category_rates = (
        df.groupby("category", observed=True)["is_fraud"].mean().sort_values(
            ascending=False
        )
    )
    top_category = category_rates.index[0]
    top_category_rate = category_rates.iloc[0] * 100
    online_rate = (
        df.loc[df["is_online_category"] == 1, "is_fraud"].mean() * 100
    )
    offline_rate = (
        df.loc[df["is_online_category"] == 0, "is_fraud"].mean() * 100
    )
    hour_rates = (
        df.groupby("transaction_hour", observed=True)["is_fraud"].mean() * 100
    )
    top_hour = int(hour_rates.idxmax())
    top_hour_rate = hour_rates.max()
    weekday_rates = (
        df.groupby("transaction_weekday", observed=True)["is_fraud"].mean() * 100
    )
    top_weekday = weekday_rates.idxmax()
    age_rates = (
        df.groupby("age_group", observed=True)["is_fraud"].mean() * 100
    )
    top_age_group = age_rates.idxmax()
    top_age_rate = age_rates.max()
    fraud_distance = df.loc[df["is_fraud"] == 1, "distance_km"].median()
    legit_distance = df.loc[df["is_fraud"] == 0, "distance_km"].median()
    population_rates = (
        df.groupby("city_pop_bin", observed=True)["is_fraud"].mean() * 100
    )
    top_population_bin = population_rates.idxmax()
    top_population_rate = population_rates.max()
    outlier_count = report["outlier_counts"]["amt"]

    return [
        f"1. The test split contains {len(df):,} valid transactions and {df.shape[1]} columns after cleaning.",
        f"2. Fraud is rare: {fraud_count:,} transactions ({fraud_rate:.3f}%) are labeled fraudulent.",
        f"3. Fraudulent transactions have a median amount of USD {fraud_median:,.2f}, versus USD {legit_median:,.2f} for legitimate transactions.",
        f"4. {top_category} has the highest category fraud rate at {top_category_rate:.2f}%.",
        f"5. Online categories have a {online_rate:.2f}% fraud rate, compared with {offline_rate:.2f}% for other categories.",
        f"6. Hour {top_hour:02d}:00 has the highest fraud rate at {top_hour_rate:.2f}%.",
        f"7. {top_weekday} has the highest weekday fraud rate.",
        f"8. Age group {top_age_group} has the highest fraud rate at {top_age_rate:.2f}%.",
        f"9. Fraudulent transactions have a median card-to-merchant distance of {fraud_distance:.2f} km, versus {legit_distance:.2f} km for legitimate transactions.",
        f"10. City population range {top_population_bin} has the highest fraud rate at {top_population_rate:.2f}%; amount IQR fences identify {outlier_count:,} amount outliers retained for analysis.",
    ]


def write_summary(
    report: dict,
    validation: dict,
    observations: list[str],
    df: pd.DataFrame,
) -> None:
    """Write dimensions, statistics, validation, features, and observations."""
    numeric_columns = [
        "amt",
        "city_pop",
        "age",
        "distance_km",
        "card_transaction_count",
        "card_mean_amount",
        "card_amount_deviation",
    ]
    categorical_columns = [
        "category",
        "gender",
        "transaction_weekday",
        "age_group",
        "amount_bin",
        "distance_bin",
        "city_pop_bin",
    ]
    lines = [
        "FRAUD DETECTION EDA AND FEATURE ENGINEERING SUMMARY",
        "",
        f"Original shape: {report['original_shape']}",
        f"Original missing values: {report['original_missing']}",
        f"Original duplicate rows: {report['original_duplicates']}",
        f"Invalid rows removed: {report['invalid_rows_removed']}",
        f"Duplicate rows removed after validation: {report['duplicate_rows_removed']}",
        f"Cleaned shape: {report['cleaned_shape']}",
        f"Final shape: {validation['final_shape']}",
        f"Engineered feature count: {validation['feature_count']}",
        f"Missing engineered values: {validation['missing_engineered_values']}",
        f"Original memory usage (MB): {report['original_memory_mb']:.2f}",
        f"Cleaned memory usage (MB): {report['cleaned_memory_mb']:.2f}",
        f"Amount IQR outliers retained: {report['outlier_counts']['amt']}",
        f"City population IQR outliers retained: {report['outlier_counts']['city_pop']}",
        f"Distance IQR outliers retained: {report['outlier_counts']['distance_km']}",
        "",
        "NUMERIC DESCRIPTIVE STATISTICS",
        df[numeric_columns].describe().T.to_string(),
        "",
        "CATEGORICAL DESCRIPTIVE STATISTICS",
        df[categorical_columns].describe(include="all").T.to_string(),
        "",
        "KEY OBSERVATIONS",
        *observations,
        "",
        "ENGINEERED FEATURE DEFINITIONS",
        "transaction_hour / weekday / month / day: calendar-time components.",
        "is_weekend: Saturday or Sunday indicator.",
        "age / age_group: cardholder age at transaction time and ranges.",
        "merchant_frequency / category_frequency: dataset occurrence counts.",
        "card_transaction_count / card_mean_amount / card_amount_deviation: card-level behavior.",
        "card_unique_merchants: distinct merchant count for each card.",
        "distance_km / distance_bin: haversine card-to-merchant distance.",
        "amount_bin / is_large_amount / is_small_amount: amount ranges and flags.",
        "city_pop_bin / is_high_population_city: population ranges and flag.",
        "is_online_category: shopping_net or misc_net indicator.",
        "is_high_distance: card-to-merchant distance of at least 100 km.",
        "",
        "ASSUMPTIONS AND LIMITATIONS",
        "- fraudTest.csv is the test split and is analyzed as a standalone dataset.",
        "- The test split is severely imbalanced, so fraud rates are descriptive.",
        "- Amount and population outliers are retained because they can be meaningful.",
        "- Card and frequency aggregates are target-independent but should be learned from training data in a predictive workflow.",
        "- Associations do not establish causation.",
    ]
    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Place the original dataset at {DATA_PATH} or update DATA_PATH."
        )

    cleaned, report = load_and_clean(DATA_PATH)
    featured = engineer_features(cleaned)
    validation = validate_features(featured)
    report["outlier_counts"]["distance_km"] = iqr_outlier_count(
        featured["distance_km"]
    )

    processed = featured[PROCESSED_COLUMNS].copy()
    processed.to_csv(PROCESSED_PATH, index=False)
    create_visualizations(featured)
    observations = compute_observations(featured, report)
    write_summary(report, validation, observations, featured)

    print(f"Original shape: {report['original_shape']}")
    print(f"Cleaned shape: {report['cleaned_shape']}")
    print(f"Final shape: {validation['final_shape']}")
    print(f"Processed CSV: {PROCESSED_PATH}")
    print(f"Summary: {SUMMARY_PATH}")
    print("\n".join(observations))


if __name__ == "__main__":
    main()
