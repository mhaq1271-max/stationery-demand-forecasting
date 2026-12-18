"""Test how missing product-date assumptions affect forecast performance."""

from pathlib import Path
import json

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
TABLES.mkdir(parents=True, exist_ok=True)

DATA_FILE = OUTPUTS / "cleaned_sales_with_features.csv"
sales = pd.read_csv(DATA_FILE, parse_dates=["Date"])

items = sorted(sales["Item"].unique())
categories = sales.groupby("Item")["Category"].first().to_dict()
all_dates = pd.date_range(
    sales["Date"].min(), sales["Date"].max(), freq="D"
)
recorded_dates = set(sales["Date"].unique())

index = pd.MultiIndex.from_product(
    [items, all_dates], names=["Item", "Date"]
)

observed = (
    sales.groupby(["Item", "Date"])["Quantity_Sold"]
    .sum()
    .reindex(index)
    .rename("Demand")
    .reset_index()
)

observed["Category"] = observed["Item"].map(categories)
shop_date_recorded = observed["Date"].isin(recorded_dates)

# Treatment A: absent products on recorded shop dates are zero.
panel_a = observed.copy()
panel_a.loc[
    shop_date_recorded & panel_a["Demand"].isna(), "Demand"
] = 0.0

# Treatment B: all absent product-date combinations remain unknown.
panel_b = observed.copy()

categorical_features = ["Item", "Category"]
numeric_features = [
    "Day_Of_Week", "Month", "Day_Of_Year", "Year",
    "Is_Weekend", "Is_School_Session", "Is_Exam_Season",
    "Is_Diwali_Season_Proxy", "Is_Summer_Slow_Season",
    "Day_Number", "Lag_1", "Lag_7", "Lag_14", "Lag_28",
    "Rolling_Mean_7", "Rolling_Mean_28",
]
features = categorical_features + numeric_features


def add_features(panel):
    result = panel.sort_values(
        ["Item", "Date"]
    ).copy()

    result["Day_Of_Week"] = result["Date"].dt.day_of_week
    result["Month"] = result["Date"].dt.month
    result["Day_Of_Year"] = result["Date"].dt.day_of_year
    result["Year"] = result["Date"].dt.year
    result["Is_Weekend"] = (
        result["Day_Of_Week"] >= 5
    ).astype(int)
    result["Is_School_Session"] = (
        result["Month"].isin([4, 7])
    ).astype(int)
    result["Is_Exam_Season"] = (
        result["Month"].isin([2, 3, 9])
    ).astype(int)
    result["Is_Diwali_Season_Proxy"] = (
        result["Month"].isin([10, 11])
    ).astype(int)
    result["Is_Summer_Slow_Season"] = (
        result["Month"].isin([5, 6])
    ).astype(int)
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
                lambda x: x.shift(1).rolling(
                    window, min_periods=window
                ).mean()
            )
        )

    return result


featured_a = add_features(panel_a)
featured_b = add_features(panel_b)

# Use the same final 90-calendar-day test period.
test_start = all_dates.max() - pd.Timedelta(days=89)


def eligible(data):
    return data.dropna(
        subset=["Demand"] + numeric_features
    ).copy()


eligible_a = eligible(featured_a)
eligible_b = eligible(featured_b)

train_a = eligible_a[eligible_a["Date"] < test_start]
train_b = eligible_b[eligible_b["Date"] < test_start]

test_a = eligible_a[eligible_a["Date"] >= test_start]
test_b = eligible_b[eligible_b["Date"] >= test_start]

# Evaluate both treatments on exactly the same product-date observations.
common_keys = pd.MultiIndex.from_frame(
    test_a[["Item", "Date"]]
).intersection(
    pd.MultiIndex.from_frame(test_b[["Item", "Date"]])
)

if len(common_keys) == 0:
    raise ValueError(
        "No common eligible test observations. "
        "The sensitivity comparison cannot be calculated."
    )

key_a = pd.MultiIndex.from_frame(test_a[["Item", "Date"]])
key_b = pd.MultiIndex.from_frame(test_b[["Item", "Date"]])

test_a_common = (
    test_a.set_index(["Item", "Date"])
    .loc[common_keys]
    .reset_index()
)
test_b_common = (
    test_b.set_index(["Item", "Date"])
    .loc[common_keys]
    .reset_index()
)

if not np.allclose(
    test_a_common["Demand"],
    test_b_common["Demand"],
):
    raise ValueError("Actual targets differ between treatments.")

def make_model():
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

    return Pipeline(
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


model_a = make_model()
model_b = make_model()

model_a.fit(train_a[features], train_a["Demand"])
model_b.fit(train_b[features], train_b["Demand"])

pred_a = np.maximum(
    0, model_a.predict(test_a_common[features])
)
pred_b = np.maximum(
    0, model_b.predict(test_b_common[features])
)

actual = test_a_common["Demand"].to_numpy(dtype=float)

def calculate_metrics(actual, predicted):
    denominator = np.abs(actual).sum()
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(
            mean_squared_error(actual, predicted) ** 0.5
        ),
        "WAPE_percent": float(
            100 * np.abs(actual - predicted).sum() / denominator
        ) if denominator else None,
    }


results = pd.DataFrame([
    {
        "Treatment": "A - Product gaps assumed zero",
        **calculate_metrics(actual, pred_a),
    },
    {
        "Treatment": "B - Product gaps remain unknown",
        **calculate_metrics(actual, pred_b),
    },
])

results.to_csv(
    TABLES / "missing_data_sensitivity_results.csv",
    index=False,
)

comparison = pd.DataFrame({
    "Item": test_a_common["Item"],
    "Date": test_a_common["Date"],
    "Actual_Demand": actual,
    "Treatment_A_Prediction": pred_a,
    "Treatment_B_Prediction": pred_b,
})
comparison.to_csv(
    TABLES / "missing_data_sensitivity_predictions.csv",
    index=False,
)

summary = {
    "test_start": str(test_start.date()),
    "test_end": str(all_dates.max().date()),
    "treatment_a_training_rows": int(len(train_a)),
    "treatment_b_training_rows": int(len(train_b)),
    "treatment_a_eligible_test_rows": int(len(test_a)),
    "treatment_b_eligible_test_rows": int(len(test_b)),
    "common_test_rows": int(len(common_keys)),
    "treatment_a_test_coverage_percent": round(
        100 * len(common_keys) / len(test_a), 2
    ) if len(test_a) else None,
    "treatment_b_test_coverage_percent": round(
        100 * len(common_keys) / len(test_b), 2
    ) if len(test_b) else None,
    "comparison_method": (
        "Both Random Forest models are evaluated on identical "
        "product-date test observations."
    ),
    "results": results.to_dict(orient="records"),
}

(OUTPUTS / "missing_data_sensitivity_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)

print("MISSING-DATA SENSITIVITY ANALYSIS")
print("Test period:", test_start.date(), "to", all_dates.max().date())
print("Treatment A training rows:", len(train_a))
print("Treatment B training rows:", len(train_b))
print("Treatment A eligible test rows:", len(test_a))
print("Treatment B eligible test rows:", len(test_b))
print("Common test observations:", len(common_keys))
print()
print(results.to_string(index=False))
print()
print("Saved sensitivity results and predictions.")
