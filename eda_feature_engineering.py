"""Reproducible EDA and feature engineering for the flight-price CSV."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "flight_price.csv"
PROCESSED_PATH = BASE_DIR / "flight_price_processed.csv"
SUMMARY_PATH = BASE_DIR / "eda_summary.txt"
FIGURES_DIR = BASE_DIR / "figures"


def load_and_clean(path: Path) -> tuple[pd.DataFrame, dict]:
    """Load the CSV, clean data-quality issues, and return a change report."""
    raw = pd.read_csv(path)
    report = {
        "original_shape": raw.shape,
        "original_missing": int(raw.isna().sum().sum()),
        "original_duplicates": int(raw.duplicated().sum()),
        "original_memory_mb": raw.memory_usage(deep=True).sum() / 1024**2,
    }

    df = raw.copy()
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")

    categorical_columns = [
        "airline",
        "flight",
        "source_city",
        "departure_time",
        "stops",
        "arrival_time",
        "destination_city",
        "class",
    ]
    for column in categorical_columns:
        df[column] = df[column].astype("string").str.strip()

    df["departure_time"] = df["departure_time"].str.replace("_", " ", regex=False)
    df["arrival_time"] = df["arrival_time"].str.replace("_", " ", regex=False)
    df["stops"] = df["stops"].str.lower()

    invalid_duration = df["duration"] <= 0
    invalid_days = ~df["days_left"].between(1, 49)
    invalid_price = df["price"] <= 0
    invalid_rows = invalid_duration | invalid_days | invalid_price

    valid_stops = {"zero", "one", "two_or_more"}
    valid_times = {
        "Early Morning",
        "Morning",
        "Afternoon",
        "Evening",
        "Night",
        "Late Night",
    }
    invalid_stops = ~df["stops"].isin(valid_stops)
    invalid_departure = ~df["departure_time"].isin(valid_times)
    invalid_arrival = ~df["arrival_time"].isin(valid_times)
    invalid_rows |= invalid_stops | invalid_departure | invalid_arrival

    report["invalid_rows_removed"] = int(invalid_rows.sum())
    df = df.loc[~invalid_rows].copy()
    report["duplicate_rows_removed"] = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    report["cleaned_shape"] = df.shape
    report["cleaned_missing"] = int(df.isna().sum().sum())
    report["cleaned_memory_mb"] = df.memory_usage(deep=True).sum() / 1024**2
    return df, report


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create meaningful, target-independent features."""
    out = df.copy()

    out["route"] = out["source_city"] + " to " + out["destination_city"]
    out["route_airline"] = out["route"] + " | " + out["airline"]
    out["route_class"] = out["route"] + " | " + out["class"]
    out["flight_prefix"] = out["flight"].str.split("-", n=1).str[0]

    out["route_frequency"] = out.groupby("route")["route"].transform("count")
    out["airline_frequency"] = out.groupby("airline")["airline"].transform("count")
    out["flight_frequency"] = out.groupby("flight")["flight"].transform("count")
    out["route_airline_frequency"] = (
        out.groupby("route_airline")["route_airline"].transform("count")
    )
    out["route_class_frequency"] = (
        out.groupby("route_class")["route_class"].transform("count")
    )
    out["source_frequency"] = out.groupby("source_city")["source_city"].transform("count")
    out["destination_frequency"] = (
        out.groupby("destination_city")["destination_city"].transform("count")
    )

    stops_map = {"zero": 0, "one": 1, "two_or_more": 2}
    out["stops_numeric"] = out["stops"].map(stops_map)
    out["is_nonstop"] = (out["stops_numeric"] == 0).astype("int8")
    out["has_multiple_stops"] = (out["stops_numeric"] >= 2).astype("int8")
    out["duration_per_stop"] = out["duration"] / (out["stops_numeric"] + 1)

    out["duration_bin"] = pd.cut(
        out["duration"],
        bins=[0, 3, 6, 10, 15, 25, 50],
        labels=[
            "0-3h",
            "3-6h",
            "6-10h",
            "10-15h",
            "15-25h",
            "25-50h",
        ],
        include_lowest=True,
    )
    out["days_left_bin"] = pd.cut(
        out["days_left"],
        bins=[0, 7, 14, 30, 49],
        labels=["0-7d", "8-14d", "15-30d", "31-49d"],
        include_lowest=True,
    )
    out["booking_urgency"] = pd.cut(
        out["days_left"],
        bins=[0, 7, 14, 49],
        labels=["urgent", "soon", "planned"],
        include_lowest=True,
    )

    time_order = {
        "Early Morning": 0,
        "Morning": 1,
        "Afternoon": 2,
        "Evening": 3,
        "Night": 4,
        "Late Night": 5,
    }
    out["departure_time_order"] = out["departure_time"].map(time_order)
    out["arrival_time_order"] = out["arrival_time"].map(time_order)
    out["same_time_period"] = (
        out["departure_time"] == out["arrival_time"]
    ).astype("int8")
    out["is_business_class"] = (out["class"] == "Business").astype("int8")
    out["is_long_flight"] = (out["duration"] >= 10).astype("int8")
    out["is_short_flight"] = (out["duration"] <= 3).astype("int8")

    return out


def validate_features(df: pd.DataFrame) -> dict:
    """Validate engineered feature types and values."""
    required = [
        "route",
        "route_airline",
        "route_class",
        "flight_prefix",
        "route_frequency",
        "airline_frequency",
        "flight_frequency",
        "route_airline_frequency",
        "route_class_frequency",
        "source_frequency",
        "destination_frequency",
        "stops_numeric",
        "is_nonstop",
        "has_multiple_stops",
        "duration_per_stop",
        "duration_bin",
        "days_left_bin",
        "booking_urgency",
        "departure_time_order",
        "arrival_time_order",
        "same_time_period",
        "is_business_class",
        "is_long_flight",
        "is_short_flight",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise AssertionError(f"Missing engineered features: {missing}")
    if df[required].isna().sum().sum():
        raise AssertionError("Engineered features contain missing values")
    if not df["stops_numeric"].isin([0, 1, 2]).all():
        raise AssertionError("stops_numeric contains invalid values")
    if (df["duration_per_stop"] <= 0).any():
        raise AssertionError("duration_per_stop contains invalid values")
    return {
        "feature_count": len(required),
        "missing_engineered_values": int(df[required].isna().sum().sum()),
        "final_shape": df.shape,
    }


def create_visualizations(df: pd.DataFrame) -> None:
    """Create a concise set of EDA plots."""
    FIGURES_DIR.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(df["price"], bins=60, kde=True, ax=ax)
    ax.set(title="Flight Price Distribution", xlabel="Price (INR)", ylabel="Count")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_price_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=df, x="class", y="price", ax=ax)
    ax.set(title="Price by Travel Class", xlabel="Class", ylabel="Price (INR)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_price_by_class.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.scatterplot(
        data=df.sample(n=min(20_000, len(df)), random_state=42),
        x="duration",
        y="price",
        hue="class",
        alpha=0.35,
        ax=ax,
    )
    ax.set(title="Duration vs Price", xlabel="Duration (hours)", ylabel="Price (INR)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_duration_vs_price.png", dpi=150)
    plt.close(fig)

    airline_price = df.groupby("airline", observed=True)["price"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(10, 5))
    airline_price.plot(kind="bar", ax=ax)
    ax.set(
        title="Average Price by Airline",
        xlabel="Airline",
        ylabel="Average Price (INR)",
    )
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_average_price_by_airline.png", dpi=150)
    plt.close(fig)

    days_price = df.groupby("days_left", observed=True)["price"].median()
    fig, ax = plt.subplots(figsize=(10, 5))
    days_price.plot(marker="o", ax=ax)
    ax.set(
        title="Median Price by Days Left",
        xlabel="Days Left",
        ylabel="Median Price (INR)",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_median_price_by_days_left.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=df, x="stops", y="price", ax=ax)
    ax.set(title="Price by Stop Count", xlabel="Stops", ylabel="Price (INR)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_price_by_stops.png", dpi=150)
    plt.close(fig)

    numeric = df[["duration", "days_left", "price", "stops_numeric"]]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="vlag", ax=ax)
    ax.set(title="Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    route_price = (
        df.groupby("route", observed=True)["price"].median().sort_values().tail(15)
    )
    fig, ax = plt.subplots(figsize=(11, 7))
    route_price.plot(kind="barh", ax=ax)
    ax.set(
        title="Top 15 Routes by Median Price",
        xlabel="Median Price (INR)",
        ylabel="Route",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_top_routes_by_median_price.png", dpi=150)
    plt.close(fig)


def compute_observations(df: pd.DataFrame) -> list[str]:
    """Generate 10 data-supported observations."""
    median_price = df["price"].median()
    mean_price = df["price"].mean()
    business_median = df.loc[df["class"] == "Business", "price"].median()
    economy_median = df.loc[df["class"] == "Economy", "price"].median()
    duration_corr = df["duration"].corr(df["price"])
    days_corr = df["days_left"].corr(df["price"])
    cheapest_airline = df.groupby("airline")["price"].mean().idxmin()
    costliest_airline = df.groupby("airline")["price"].mean().idxmax()
    nonstop_median = df.loc[df["stops_numeric"] == 0, "price"].median()
    one_stop_median = df.loc[df["stops_numeric"] == 1, "price"].median()
    urgent_median = df.loc[df["days_left"] <= 7, "price"].median()
    planned_median = df.loc[df["days_left"] >= 31, "price"].median()
    top_route = df.groupby("route")["price"].median().idxmax()
    top_route_median = df.groupby("route")["price"].median().max()
    top_airline = df["airline"].value_counts().idxmax()
    top_airline_count = df["airline"].value_counts().max()
    most_common_time = df["departure_time"].value_counts().idxmax()
    return [
        f"1. The dataset contains {len(df):,} valid rows and {df.shape[1]} columns after cleaning.",
        f"2. Median fare is INR {median_price:,.0f}, while mean fare is INR {mean_price:,.0f}, showing a right-skewed distribution.",
        f"3. Business median fare (INR {business_median:,.0f}) is about {business_median / economy_median:.1f}x Economy median fare (INR {economy_median:,.0f}).",
        f"4. Duration and price have a correlation of {duration_corr:.3f}; longer flights tend to cost more, but duration explains only part of the fare.",
        f"5. Days left and price have a correlation of {days_corr:.3f}; fares generally decline as the booking horizon grows.",
        f"6. {cheapest_airline} has the lowest average fare, while {costliest_airline} has the highest average fare.",
        f"7. Non-stop median fare is INR {nonstop_median:,.0f}, compared with INR {one_stop_median:,.0f} for one-stop flights.",
        f"8. Urgent bookings (7 days or fewer) have a median fare of INR {urgent_median:,.0f}, versus INR {planned_median:,.0f} for bookings 31 days or more ahead.",
        f"9. {top_route} has the highest route median fare at INR {top_route_median:,.0f}.",
        f"10. {top_airline} is the most frequent airline ({top_airline_count:,} rows), and {most_common_time} is the most common departure period.",
    ]


def write_summary(
    report: dict, validation: dict, observations: list[str], df: pd.DataFrame
) -> None:
    """Write a machine-readable text summary for reproducibility."""
    lines = [
        "FLIGHT PRICE EDA AND FEATURE ENGINEERING SUMMARY",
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
        "",
        "KEY OBSERVATIONS",
        *observations,
        "",
        "ENGINEERED FEATURE DEFINITIONS",
        "route: source city to destination city.",
        "route_airline / route_class: route combined with airline or class.",
        "flight_prefix: airline code extracted from flight number.",
        "route_frequency / airline_frequency / flight_frequency: occurrence counts.",
        "route_airline_frequency / route_class_frequency: combined-group counts.",
        "source_frequency / destination_frequency: city occurrence counts.",
        "stops_numeric: zero=0, one=1, two_or_more=2.",
        "is_nonstop / has_multiple_stops: binary stop indicators.",
        "duration_per_stop: duration divided by stops plus one.",
        "duration_bin / days_left_bin / booking_urgency: meaningful binnings.",
        "departure_time_order / arrival_time_order: ordered time-period codes.",
        "same_time_period: departure and arrival period match.",
        "is_business_class / is_long_flight / is_short_flight: binary domain flags.",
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
    featured.to_csv(PROCESSED_PATH, index=False)
    create_visualizations(featured)
    observations = compute_observations(featured)
    write_summary(report, validation, observations, featured)

    print(f"Original shape: {report['original_shape']}")
    print(f"Cleaned shape: {report['cleaned_shape']}")
    print(f"Final shape: {validation['final_shape']}")
    print(f"Processed CSV: {PROCESSED_PATH}")
    print(f"Summary: {SUMMARY_PATH}")
    print("\n".join(observations))


if __name__ == "__main__":
    main()
