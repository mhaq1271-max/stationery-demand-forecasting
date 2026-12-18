"""Validate key generated files after running the project pipeline."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "stationery_sales_2024_2025.csv"
OUTPUTS = ROOT / "outputs"
TABLES = OUTPUTS / "tables"
CHARTS = OUTPUTS / "charts"

raw = pd.read_csv(DATA)
clean = pd.read_csv(OUTPUTS / "cleaned_sales_with_features.csv")
forecast = pd.read_csv(TABLES / "30_day_demand_forecast.csv", parse_dates=["Date"])
restock = pd.read_csv(TABLES / "restock_recommendations.csv")
metrics = pd.read_csv(TABLES / "model_metrics.csv")
predictions = pd.read_csv(TABLES / "test_predictions.csv")

assert len(raw) == len(clean), "Cleaned row count differs from the source row count."
assert clean.isna().sum().sum() == 0, "Cleaned data contains missing values."
assert clean.duplicated().sum() == 0, "Cleaned data contains duplicate rows."
assert (pd.to_datetime(clean["Date"]).dt.day_name() == clean["Day"]).all(), "Day labels do not match the dates."
assert np.isclose(clean["Revenue_INR"], clean["Quantity_Sold"] * clean["Unit_Price_INR"]).all(), "Revenue does not match quantity multiplied by unit price in this dataset."
assert clean["Item"].nunique() == 25, "Unexpected product count."
assert clean["Category"].nunique() == 7, "Unexpected category count."
assert len(forecast) == 25 * 30, "Forecast should contain 30 dates for each of 25 items."
assert forecast["Date"].nunique() == 30, "Forecast horizon should contain 30 unique dates."
assert forecast["Item"].nunique() == 25, "Forecast should cover all 25 items."
assert forecast["Forecast_Quantity"].notna().all(), "Forecast contains missing values."
assert (forecast["Forecast_Quantity"] >= 0).all(), "Forecast contains negative values."
assert len(restock) == 25, "Restock table should contain one row per item."
assert (restock["Suggested_Restock_Units"] >= 0).all(), "Restock table contains negative quantities."
assert len(metrics) == 2, "Expected two model metric rows."
assert len(predictions) > 0, "Holdout predictions are missing."
summary = json.loads((OUTPUTS / "project_run_summary.json").read_text(encoding="utf-8"))
assert summary["rows"] == len(clean), "Run summary row count is stale."
assert summary["forecast_start"] == str(forecast["Date"].min().date()), "Run summary forecast start is stale."
assert summary["forecast_end"] == str(forecast["Date"].max().date()), "Run summary forecast end is stale."
for name in ["monthly_revenue.png", "top_items.png", "category_trends.png", "next_30_day_forecast.png"]:
    path = CHARTS / name
    assert path.exists() and path.stat().st_size > 0, f"Missing or empty chart: {name}"

print("VALIDATION PASSED")
print(f"Rows: {len(clean):,} | Items: {clean.Item.nunique()} | Categories: {clean.Category.nunique()}")
print(f"Forecast: {forecast.Date.min().date()} to {forecast.Date.max().date()} ({len(forecast)} rows)")
print(f"Restock recommendations: {len(restock)}")
print(metrics.to_string(index=False))
