"""Evaluate demand models with explicit handling of unknown calendar dates."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
TABLES = OUTPUTS / "tables"
CHARTS = OUTPUTS / "charts"
CLEANED_DATA = OUTPUTS / "cleaned_sales_with_features.csv"
SOURCE_DATA = ROOT / "data" / "stationery_sales_2024_2025.csv"

TABLES.mkdir(parents=True, exist_ok=True)
CHARTS.mkdir(parents=True, exist_ok=True)

sales = pd.read_csv(CLEANED_DATA, parse_dates=["Date"])
source = pd.read_csv(SOURCE_DATA)

items = sorted(sales["Item"].unique())
item_categories = sales.groupby("Item")["Category"].first().to_dict()

all_dates = pd.date_range(
    sales["Date"].min(), sales["Date"].max(), freq="D"
)
recorded_dates = pd.DatetimeIndex(sales["Date"].unique())
recorded_date_set = set(recorded_dates)

# Build a complete product-date index.
# Missing products on recorded shop dates are assumed to have zero sales.
# Entirely missing shop dates remain unknown (NaN).
item_date_index = pd.MultiIndex.from_product(
    [items, all_dates], names=["Item", "Date"]
)

daily_panel = (
    sales.groupby(["Item", "Date"])["Quantity_Sold"]
    .sum()
    .reindex(item_date_index)
    .rename("Demand")
    .reset_index()
)

shop_recorded_by_date = daily_panel["Date"].isin(recorded_date_set)
missing_product_on_recorded_date = (
    shop_recorded_by_date & daily_panel["Demand"].isna()
)
daily_panel.loc[missing_product_on_recorded_date, "Demand"] = 0.0

daily_panel["Category"] = daily_panel["Item"].map(item_categories)
daily_panel = daily_panel.sort_values(["Item", "Date"]).reset_index(drop=True)

unknown_date_count = int(
    daily_panel.loc[~shop_recorded_by_date, "Date"].nunique()
)
assumed_zero_count = int(missing_product_on_recorded_date.sum())


def create_features(data):
    """Create features using only earlier calendar observations."""
    result = data.copy()

    result["Day_Of_Week"] = result["Date"].dt.day_of_week
    result["Month"] = result["Date"].dt.month
    result["Day_Of_Year"] = result["Date"].dt.day_of_year
    result["Year"] = result["Date"].dt.year
    result["Is_Weekend"] = (result["Day_Of_Week"] >= 5).astype(int)
    result["Is_School_Session"] = result["Month"].isin([4, 7]).astype(int)
    result["Is_Exam_Season"] = result["Month"].isin([2, 3, 9]).astype(int)
    result["Is_Diwali_Season_Proxy"] = result["Month"].isin([10, 11]).astype(int)
    result["Is_Summer_Slow_Season"] = result["Month"].isin([5, 6]).astype(int)
    result["Day_Number"] = (
        result["Date"] - result["Date"].min()
    ).dt.days

    for lag in [1, 7, 14, 28]:
        result[f"Lag_{lag}"] = (
            result.groupby("Item")["Demand"].shift(lag)
        )

    for window in [7, 28]:
        result[f"Rolling_Mean_{window}"] = (
            result.groupby("Item")["Demand"]
            .transform(
                lambda values: values.shift(1).rolling(
                    window=window, min_periods=window
                ).mean()
            )
        )

    return result


categorical_features = ["Item", "Category"]
numeric_features = [
    "Day_Of_Week",
    "Month",
    "Day_Of_Year",
    "Year",
    "Is_Weekend",
    "Is_School_Session",
    "Is_Exam_Season",
    "Is_Diwali_Season_Proxy",
    "Is_Summer_Slow_Season",
    "Day_Number",
    "Lag_1",
    "Lag_7",
    "Lag_14",
    "Lag_28",
    "Rolling_Mean_7",
    "Rolling_Mean_28",
]
model_features = categorical_features + numeric_features

featured_data = create_features(daily_panel)

# Exclude unknown targets and any rows whose historical features cross
# a completely unobserved calendar date.
feature_data = featured_data.dropna(
    subset=["Demand"] + numeric_features
).copy()

# Keep the existing final-90-calendar-day benchmark.
test_start = daily_panel["Date"].max() - pd.Timedelta(days=89)
train_data = feature_data[feature_data["Date"] < test_start].copy()
test_data = feature_data[feature_data["Date"] >= test_start].copy()

if train_data.empty or test_data.empty:
    raise ValueError(
        "Training or testing data is empty after excluding unknown "
        "targets and unavailable historical features."
    )

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features,
        ),
        ("numeric", "passthrough", numeric_features),
    ]
)

random_forest = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=160,
                max_depth=16,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=1,
            ),
        ),
    ]
)

random_forest.fit(
    train_data[model_features],
    train_data["Demand"],
)

random_forest_predictions = np.maximum(
    0,
    random_forest.predict(test_data[model_features]),
)
seasonal_naive_predictions = np.maximum(
    0,
    test_data["Lag_7"].to_numpy(dtype=float),
)

actual = test_data["Demand"].to_numpy(dtype=float)

metrics = pd.DataFrame(
    [
        {
            "Model": "Seasonal naive baseline (7-day lag)",
            "MAE": mean_absolute_error(actual, seasonal_naive_predictions),
            "RMSE": mean_squared_error(
                actual, seasonal_naive_predictions
            ) ** 0.5,
        },
        {
            "Model": "Random Forest Regressor",
            "MAE": mean_absolute_error(actual, random_forest_predictions),
            "RMSE": mean_squared_error(
                actual, random_forest_predictions
            ) ** 0.5,
        },
    ]
)
metrics.to_csv(TABLES / "model_metrics.csv", index=False)

holdout_predictions = pd.DataFrame(
    {
        "Date": test_data["Date"].to_numpy(),
        "Item": test_data["Item"].to_numpy(),
        "Actual_Demand": actual,
        "Baseline_Prediction": seasonal_naive_predictions,
        "Random_Forest_Prediction": random_forest_predictions,
    }
)
holdout_predictions.to_csv(
    TABLES / "test_predictions.csv", index=False
)

# Generate the next 30 calendar days recursively.
future_dates = pd.date_range(
    daily_panel["Date"].max() + pd.Timedelta(days=1),
    periods=30,
    freq="D",
)

forecast_rows = []

for item in items:
    item_history = (
        daily_panel.loc[daily_panel["Item"] == item]
        .sort_values("Date")["Demand"]
        .astype(float)
        .tolist()
    )

    if len(item_history) < 28 or not np.isfinite(item_history[-28:]).all():
        raise ValueError(
            f"The latest 28 daily observations for {item!r} contain "
            "unknown values. Future forecasting requires a valid "
            "28-day history."
        )

    for forecast_date in future_dates:
        month = forecast_date.month
        day_of_week = forecast_date.day_of_week

        feature_row = {
            "Item": item,
            "Category": item_categories[item],
            "Date": forecast_date,
            "Day_Of_Week": day_of_week,
            "Month": month,
            "Day_Of_Year": forecast_date.day_of_year,
            "Year": forecast_date.year,
            "Is_Weekend": int(day_of_week >= 5),
            "Is_School_Session": int(month in [4, 7]),
            "Is_Exam_Season": int(month in [2, 3, 9]),
            "Is_Diwali_Season_Proxy": int(month in [10, 11]),
            "Is_Summer_Slow_Season": int(month in [5, 6]),
            "Day_Number": (
                forecast_date - daily_panel["Date"].min()
            ).days,
            "Lag_1": item_history[-1],
            "Lag_7": item_history[-7],
            "Lag_14": item_history[-14],
            "Lag_28": item_history[-28],
            "Rolling_Mean_7": np.mean(item_history[-7:]),
            "Rolling_Mean_28": np.mean(item_history[-28:]),
        }

        feature_frame = pd.DataFrame([feature_row])[model_features]
        predicted_demand = max(
            0.0,
            float(random_forest.predict(feature_frame)[0]),
        )

        forecast_rows.append(
            {
                "Date": forecast_date,
                "Item": item,
                "Category": item_categories[item],
                "Forecast_Quantity": predicted_demand,
            }
        )
        item_history.append(predicted_demand)

forecast = pd.DataFrame(forecast_rows)
forecast.to_csv(TABLES / "30_day_demand_forecast.csv", index=False)

# Forecast chart.
forecast_total = forecast.groupby("Date")["Forecast_Quantity"].sum()
plt.figure(figsize=(10, 5))
plt.plot(forecast_total.index, forecast_total.values, marker="o")
plt.title("Total Forecast Demand - Next 30 Days")
plt.xlabel("Date")
plt.ylabel("Forecast units")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(CHARTS / "next_30_day_forecast.png", dpi=180)
plt.close()

# Retain the existing illustrative restock calculation.
# This is not yet the cost-optimized policy tested in a later stage.
recent_start = daily_panel["Date"].max() - pd.Timedelta(days=89)
recent_demand = daily_panel[daily_panel["Date"] >= recent_start]
restock_rows = []

for item in items:
    item_recent_demand = (
        recent_demand.loc[
            recent_demand["Item"] == item, "Demand"
        ].dropna()
    )

    daily_demand_std = (
        item_recent_demand.std(ddof=1)
        if len(item_recent_demand) > 1
        else 0.0
    )

    safety_stock = int(
        np.ceil(1.65 * daily_demand_std * np.sqrt(7))
    )

    total_forecast_demand = float(
        forecast.loc[
            forecast["Item"] == item, "Forecast_Quantity"
        ].sum()
    )

    suggested_restock = int(
        max(0, np.ceil(total_forecast_demand + safety_stock))
    )

    restock_rows.append(
        {
            "Item": item,
            "Category": item_categories[item],
            "Forecast_Demand_Next_30_Days": round(
                total_forecast_demand, 1
            ),
            "Safety_Stock_7_Day_Lead_Time": safety_stock,
            "Assumed_Current_Stock": 0,
            "Suggested_Restock_Units": suggested_restock,
        }
    )

restock = pd.DataFrame(restock_rows).sort_values(
    "Suggested_Restock_Units", ascending=False
)
restock.to_csv(TABLES / "restock_recommendations.csv", index=False)

# Reproducibility summary.
run_summary = {
    "rows": int(len(sales)),
    "columns": int(len(source.columns)),
    "items": int(sales["Item"].nunique()),
    "categories": int(sales["Category"].nunique()),
    "date_start": str(sales["Date"].min().date()),
    "date_end": str(sales["Date"].max().date()),
    "total_quantity": int(sales["Quantity_Sold"].sum()),
    "total_revenue_inr": float(sales["Revenue_INR"].sum()),
    "missing_values": int(sales.isna().sum().sum()),
    "duplicate_rows": int(sales.duplicated().sum()),
    "recorded_calendar_days": int(len(recorded_dates)),
    "unknown_calendar_days": unknown_date_count,
    "assumed_zero_product_date_combinations": assumed_zero_count,
    "model_training_rows": int(len(train_data)),
    "model_testing_rows": int(len(test_data)),
    "test_start": str(test_start.date()),
    "forecast_start": str(future_dates.min().date()),
    "forecast_end": str(future_dates.max().date()),
    "evaluation_method": (
        "Rolling one-step-ahead predictions over valid rows in the "
        "final 90 calendar days; unknown dates and rows with unavailable "
        "historical features excluded."
    ),
    "missing_data_policy": (
        "Product gaps on dates with recorded shop sales are assumed "
        "zero-demand for the primary analysis. Entirely missing shop "
        "dates remain unknown. Sensitivity analysis is required."
    ),
    "metrics": metrics.to_dict(orient="records"),
}

(OUTPUTS / "project_run_summary.json").write_text(
    json.dumps(run_summary, indent=2),
    encoding="utf-8",
)

print(metrics.to_string(index=False))
print(f"Unknown calendar days: {unknown_date_count}")
print(
    "Product-date gaps assumed zero:",
    assumed_zero_count,
)
print(f"Training rows: {len(train_data):,}")
print(f"Testing rows: {len(test_data):,}")
print("Saved 30-day forecast, restock recommendations and run summary.")
