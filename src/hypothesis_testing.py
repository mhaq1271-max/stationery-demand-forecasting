from pathlib import Path
import json

import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "outputs" / "tables" / "rolling_origin_predictions.csv"
TABLES = ROOT / "outputs" / "tables"
SUMMARY = ROOT / "outputs" / "hypothesis_test_results.json"

df = pd.read_csv(PREDICTIONS)

required = [
    "Fold", "Date", "Item", "Actual",
    "Seasonal_Naive", "Random_Forest"
]
missing = [column for column in required if column not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

if df[required].isna().any().any():
    raise ValueError("Missing values found in paired prediction data.")

if df.duplicated(["Fold", "Date", "Item"]).any():
    raise ValueError("Duplicate fold-date-product observations found.")

df["Seasonal_Error"] = (
    df["Actual"] - df["Seasonal_Naive"]
).abs()
df["RF_Error"] = (
    df["Actual"] - df["Random_Forest"]
).abs()

product_errors = (
    df.groupby("Item")[["Seasonal_Error", "RF_Error"]]
    .mean()
)

if len(product_errors) != 25:
    raise ValueError(f"Expected 25 products, found {len(product_errors)}.")

result = wilcoxon(
    product_errors["Seasonal_Error"],
    product_errors["RF_Error"],
    alternative="greater"
)

reject_h0 = bool(result.pvalue < 0.05)

product_errors.to_csv(
    TABLES / "h1_product_level_errors.csv",
    index=True
)

summary = {
    "hypothesis": "H1: Random Forest has lower product-level MAE than seasonal naive.",
    "null_hypothesis": "Random Forest does not have lower product-level MAE.",
    "alternative_hypothesis": "Random Forest has lower product-level MAE.",
    "test": "One-sided paired Wilcoxon signed-rank test",
    "significance_level": 0.05,
    "products_compared": int(len(product_errors)),
    "median_seasonal_naive_product_mae": float(
        product_errors["Seasonal_Error"].median()
    ),
    "median_random_forest_product_mae": float(
        product_errors["RF_Error"].median()
    ),
    "products_where_random_forest_is_better": int(
        (product_errors["RF_Error"] < product_errors["Seasonal_Error"]).sum()
    ),
    "products_where_random_forest_is_worse": int(
        (product_errors["RF_Error"] > product_errors["Seasonal_Error"]).sum()
    ),
    "wilcoxon_statistic": float(result.statistic),
    "p_value": float(result.pvalue),
    "decision": "Reject H0" if reject_h0 else "Fail to reject H0",
    "conclusion": (
        "Evidence supports lower product-level MAE for Random Forest."
        if reject_h0
        else "Insufficient evidence that Random Forest has lower product-level MAE."
    ),
    "data_scope": "Synthetic stationery dataset; five rolling-origin evaluation folds."
}

SUMMARY.write_text(json.dumps(summary, indent=4))

print("H1 TEST COMPLETED")
print("Products compared:", len(product_errors))
print("Wilcoxon statistic:", result.statistic)
print("P-value:", result.pvalue)
print("Decision:", summary["decision"])
print("Saved:", TABLES / "h1_product_level_errors.csv")
print("Saved:", SUMMARY)
