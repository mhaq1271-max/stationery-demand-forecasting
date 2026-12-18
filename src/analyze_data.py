"""Create descriptive summary tables and exploratory-analysis charts."""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"
TABLES = OUTPUT / "tables"
CHARTS = OUTPUT / "charts"
CLEANED_DATA = OUTPUT / "cleaned_sales_with_features.csv"

TABLES.mkdir(parents=True, exist_ok=True)
CHARTS.mkdir(parents=True, exist_ok=True)

sales = pd.read_csv(CLEANED_DATA, parse_dates=["Date"])

# Monthly sales and revenue summary.
monthly = (
    sales.assign(Month=sales["Date"].dt.to_period("M").astype(str))
    .groupby("Month", as_index=False)
    .agg(
        Revenue_INR=("Revenue_INR", "sum"),
        Quantity_Sold=("Quantity_Sold", "sum"),
    )
)
monthly.to_csv(TABLES / "monthly_sales_summary.csv", index=False)

# Product ranking by total units sold.
top_items = (
    sales.groupby("Item", as_index=False)
    .agg(
        Total_Quantity=("Quantity_Sold", "sum"),
        Total_Revenue_INR=("Revenue_INR", "sum"),
    )
    .sort_values("Total_Quantity", ascending=False)
)
top_items.to_csv(TABLES / "top_items.csv", index=False)

# Category revenue by month.
category_monthly = (
    sales.assign(Month=sales["Date"].dt.to_period("M").astype(str))
    .groupby(["Month", "Category"], as_index=False)["Revenue_INR"]
    .sum()
)
category_monthly.to_csv(TABLES / "category_monthly_trends.csv", index=False)

# Chart 1: monthly revenue.
plt.figure(figsize=(12, 5))
plt.plot(monthly["Month"], monthly["Revenue_INR"], marker="o")
plt.title("Monthly Revenue (INR)")
plt.xticks(rotation=60, ha="right")
plt.ylabel("Revenue (INR)")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(CHARTS / "monthly_revenue.png", dpi=180)
plt.close()

# Chart 2: top ten products by quantity sold.
top_ten = top_items.head(10).sort_values("Total_Quantity")
plt.figure(figsize=(10, 6))
plt.barh(top_ten["Item"], top_ten["Total_Quantity"])
plt.title("Top 10 Items by Quantity Sold")
plt.xlabel("Units sold")
plt.tight_layout()
plt.savefig(CHARTS / "top_items.png", dpi=180)
plt.close()

# Chart 3: monthly revenue trends by product category.
category_pivot = category_monthly.pivot(
    index="Month", columns="Category", values="Revenue_INR"
).fillna(0)
plt.figure(figsize=(13, 6))
for category in category_pivot.columns:
    plt.plot(
        category_pivot.index,
        category_pivot[category],
        marker=".",
        label=category,
    )
plt.title("Monthly Revenue by Category")
plt.xticks(rotation=60, ha="right")
plt.ylabel("Revenue (INR)")
plt.legend(fontsize=8, ncol=2)
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(CHARTS / "category_trends.png", dpi=180)
plt.close()

print(f"Summary tables saved in {TABLES}")
print(f"Charts saved in {CHARTS}")
