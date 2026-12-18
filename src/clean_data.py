"""Clean stationery sales data and produce a reproducible quality audit."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "stationery_sales_2024_2025.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_FILE = OUTPUT_DIR / "cleaned_sales_with_features.csv"
AUDIT_FILE = OUTPUT_DIR / "data_quality_audit.json"
MISSING_DATES_FILE = OUTPUT_DIR / "missing_calendar_dates.csv"

REQUIRED_COLUMNS = [
    "Date", "Day", "Item", "Category",
    "Quantity_Sold", "Unit_Price_INR",
    "Unit_Cost_INR", "Revenue_INR",
]
NUMERIC_COLUMNS = [
    "Quantity_Sold", "Unit_Price_INR",
    "Unit_Cost_INR", "Revenue_INR",
]

# Load the original dataset.
sales = pd.read_csv(INPUT_FILE)
original_rows = len(sales)

missing_columns = sorted(set(REQUIRED_COLUMNS) - set(sales.columns))
if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

sales = sales[REQUIRED_COLUMNS].copy()

# Convert dates and numeric fields.
sales["Date"] = pd.to_datetime(sales["Date"], errors="coerce")
for column in NUMERIC_COLUMNS:
    sales[column] = pd.to_numeric(sales[column], errors="coerce")

# Record incomplete rows before excluding them.
incomplete_rows = int(sales[REQUIRED_COLUMNS].isna().any(axis=1).sum())
sales = sales.dropna(subset=REQUIRED_COLUMNS).copy()

# Remove exact duplicate records, but do not silently aggregate product-date rows.
exact_duplicates = int(sales.duplicated().sum())
sales = sales.drop_duplicates().copy()

duplicate_product_dates = int(
    sales.duplicated(subset=["Date", "Item"]).sum()
)
if duplicate_product_dates:
    raise ValueError(
        f"Found {duplicate_product_dates} duplicate Date-Item records. "
        "Investigate them before continuing."
    )

# Validate the numerical fields.
invalid_quantity = (
    (sales["Quantity_Sold"] <= 0)
    | (sales["Quantity_Sold"] % 1 != 0)
)
invalid_price_or_cost = (
    (sales["Unit_Price_INR"] <= 0)
    | (sales["Unit_Cost_INR"] <= 0)
)
invalid_revenue = sales["Revenue_INR"] < 0

expected_revenue = sales["Quantity_Sold"] * sales["Unit_Price_INR"]
revenue_mismatch = ~np.isclose(
    sales["Revenue_INR"], expected_revenue, rtol=0, atol=0.01
)

invalid_counts = {
    "nonpositive_or_noninteger_quantity": int(invalid_quantity.sum()),
    "nonpositive_price_or_cost": int(invalid_price_or_cost.sum()),
    "negative_revenue": int(invalid_revenue.sum()),
    "revenue_calculation_mismatch": int(revenue_mismatch.sum()),
}

if any(invalid_counts.values()):
    raise ValueError(
        "Data validation failed. Investigate these counts before modelling: "
        f"{invalid_counts}"
    )

# Check that the supplied weekday agrees with the date.
expected_day = sales["Date"].dt.day_name()
weekday_mismatches = int(
    (sales["Day"].astype(str).str.strip() != expected_day).sum()
)
if weekday_mismatches:
    raise ValueError(
        f"Found {weekday_mismatches} rows where Day does not match Date."
    )

# Identify missing calendar dates. These remain unknown, not zero-demand days.
all_dates = pd.date_range(
    sales["Date"].min(), sales["Date"].max(), freq="D"
)
recorded_dates = pd.DatetimeIndex(sales["Date"].unique()).sort_values()
missing_dates = all_dates.difference(recorded_dates)

missing_dates_df = pd.DataFrame({"Missing_Date": missing_dates})
missing_dates_df["Day"] = missing_dates_df["Missing_Date"].dt.day_name()

# Confirm product/category consistency.
category_counts = sales.groupby("Item")["Category"].nunique()
inconsistent_items = category_counts[category_counts > 1]
if not inconsistent_items.empty:
    raise ValueError(
        "Some products have more than one category: "
        f"{inconsistent_items.index.tolist()}"
    )

items = sorted(sales["Item"].unique())
categories = sorted(sales["Category"].unique())

# Create calendar and seasonal features.
sales["Month"] = sales["Date"].dt.month
sales["Month_Name"] = sales["Date"].dt.month_name()
sales["Weekday"] = sales["Date"].dt.day_name()
sales["Day_Of_Week"] = sales["Date"].dt.day_of_week
sales["Year"] = sales["Date"].dt.year

sales["Is_School_Session"] = sales["Month"].isin([4, 7]).astype(int)
sales["Is_Exam_Season"] = sales["Month"].isin([2, 3, 9]).astype(int)
sales["Is_Diwali_Season_Proxy"] = sales["Month"].isin([10, 11]).astype(int)
sales["Is_Summer_Slow_Season"] = sales["Month"].isin([5, 6]).astype(int)

# Calculate coverage without filling absent product-date combinations.
expected_combinations = len(all_dates) * len(items)
recorded_combinations = len(sales[["Date", "Item"]].drop_duplicates())

audit = {
    "original_rows": original_rows,
    "cleaned_rows": int(len(sales)),
    "incomplete_rows_excluded": incomplete_rows,
    "exact_duplicate_rows_removed": exact_duplicates,
    "duplicate_product_date_records": duplicate_product_dates,
    "invalid_value_counts": invalid_counts,
    "weekday_mismatches": weekday_mismatches,
    "date_start": str(sales["Date"].min().date()),
    "date_end": str(sales["Date"].max().date()),
    "expected_calendar_days": int(len(all_dates)),
    "recorded_calendar_days": int(len(recorded_dates)),
    "missing_calendar_days": int(len(missing_dates)),
    "missing_dates": [str(date.date()) for date in missing_dates],
    "number_of_products": int(len(items)),
    "number_of_categories": int(len(categories)),
    "expected_product_date_combinations": int(expected_combinations),
    "recorded_product_date_combinations": int(recorded_combinations),
    "absent_product_date_combinations": int(
        expected_combinations - recorded_combinations
    ),
    "coverage_percentage": round(
        100 * recorded_combinations / expected_combinations, 2
    ),
    "missing_date_policy": (
        "Entirely missing calendar dates are unknown and are not converted "
        "to zero-demand observations."
    ),
    "product_gap_policy": (
        "Product-level gaps on dates with other recorded sales require an "
        "explicit modelling assumption and sensitivity analysis."
    ),
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
sales.to_csv(OUTPUT_FILE, index=False)
missing_dates_df.to_csv(MISSING_DATES_FILE, index=False)
AUDIT_FILE.write_text(json.dumps(audit, indent=2), encoding="utf-8")

print("DATA CLEANING AND QUALITY AUDIT COMPLETED")
print(f"Original rows: {original_rows:,}")
print(f"Cleaned rows: {len(sales):,}")
print(f"Products: {len(items)} | Categories: {len(categories)}")
print(f"Missing calendar dates: {len(missing_dates)}")
print(f"Product-date coverage: {audit['coverage_percentage']}%")
print(f"Incomplete rows excluded: {incomplete_rows}")
print(f"Exact duplicates removed: {exact_duplicates}")
print(f"Invalid-value counts: {invalid_counts}")
print(f"Saved cleaned data: {OUTPUT_FILE}")
print(f"Saved quality audit: {AUDIT_FILE}")
print(f"Saved missing-date list: {MISSING_DATES_FILE}")
