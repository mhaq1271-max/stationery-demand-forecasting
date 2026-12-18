from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "processed" / "uci_uk_daily_product_demand.csv"
TABLES = ROOT / "outputs" / "tables"

SEED = 42
FORECAST_DAYS = 30
ACTIVITY_THRESHOLD = 240

SELECTION_CUTOFF = pd.Timestamp("2010-12-31")
EVALUATION_START = pd.Timestamp("2011-07-13")
EVALUATION_END = pd.Timestamp("2011-12-09")

ORIGINS = [
    pd.Timestamp("2011-07-13"),
    pd.Timestamp("2011-08-12"),
    pd.Timestamp("2011-09-11"),
    pd.Timestamp("2011-10-11"),
    pd.Timestamp("2011-11-10"),
]

CATEGORICAL_FEATURES = ["StockCode"]

NUMERIC_FEATURES = [
    "Month",
    "DayOfWeek",
    "IsWeekend",
    "Lag1",
    "Lag7",
    "Lag14",
    "Lag28",
    "RollingMean7",
    "RollingMean28",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted
    denominator = np.sum(np.abs(actual))

    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "WAPE_percent": (
            float(np.sum(np.abs(errors)) / denominator * 100)
            if denominator > 0 else np.nan
        ),
        "Observations": int(len(actual)),
    }


def make_features(date, stock_code, history):
    values = history[stock_code]

    row = {
        "StockCode": stock_code,
        "Month": date.month,
        "DayOfWeek": date.day_of_week,
        "IsWeekend": int(date.day_of_week >= 5),
    }

    for lag in [1, 7, 14, 28]:
        previous_date = date - pd.Timedelta(days=lag)
        row[f"Lag{lag}"] = values.get(previous_date, np.nan)

    for window in [7, 28]:
        previous_dates = pd.date_range(
            end=date - pd.Timedelta(days=1),
            periods=window,
            freq="D",
        )

        previous_values = [
            values.get(day, np.nan)
            for day in previous_dates
        ]

        valid_values = [
            value for value in previous_values
            if pd.notna(value)
        ]

        row[f"RollingMean{window}"] = (
            float(np.mean(valid_values))
            if valid_values else np.nan
        )

    return row


def make_history(panel, cutoff):
    history = {}

    past = panel[panel["Date"] < cutoff]

    for stock_code, group in past.groupby("StockCode"):
        history[stock_code] = dict(
            zip(group["Date"], group["Demand"])
        )

    return history


def main():
    if not INPUT.exists():
        raise FileNotFoundError(
            f"External dataset not found: {INPUT}"
        )

    TABLES.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(INPUT, parse_dates=["Date"])

    required = {
        "Date",
        "StockCode",
        "Quantity_Sold",
    }

    missing = required - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if data.duplicated(["Date", "StockCode"]).any():
        raise ValueError(
            "Duplicate Date-StockCode records found."
        )

    data["Quantity_Sold"] = pd.to_numeric(
        data["Quantity_Sold"],
        errors="raise",
    )

    if data["Quantity_Sold"].isna().any():
        raise ValueError("Missing demand values found.")

    if (data["Quantity_Sold"] < 0).any():
        raise ValueError("Negative demand values found.")

    # Select products using only the initial training period.
    initial = data[data["Date"] <= SELECTION_CUTOFF]

    activity = (
        initial.groupby("StockCode")
        .agg(
            Active_Dates=("Date", "nunique"),
            Total_Units=("Quantity_Sold", "sum"),
            Transaction_Rows=("Transaction_Rows", "sum"),
        )
        .reset_index()
    )

    selected = (
        activity[
            activity["Active_Dates"] >= ACTIVITY_THRESHOLD
        ]
        .sort_values(
            ["Active_Dates", "Transaction_Rows", "StockCode"],
            ascending=[False, False, True],
        )
        .reset_index(drop=True)
    )

    if len(selected) != 125:
        raise ValueError(
            "Expected 125 products from the initial-period "
            f"selection rule, but found {len(selected)}."
        )

    products = selected["StockCode"].astype(str).tolist()

    selected.to_csv(
        TABLES / "uci_external_selected_products.csv",
        index=False,
    )

    # Restrict the dataset to the fixed selected cohort.
    data = data[
        data["StockCode"].astype(str).isin(products)
    ].copy()

    data["StockCode"] = data["StockCode"].astype(str)

    # Build a complete daily product panel.
    all_dates = pd.date_range(
        data["Date"].min(),
        data["Date"].max(),
        freq="D",
    )

    calendar = pd.DataFrame({"Date": all_dates})
    product_frame = pd.DataFrame({"StockCode": products})

    panel = calendar.merge(product_frame, how="cross")

    panel = panel.merge(
        data[["Date", "StockCode", "Quantity_Sold"]],
        on=["Date", "StockCode"],
        how="left",
        validate="one_to_one",
    )

    # Missing transaction records are treated as zero recorded sales.
    panel["Demand"] = panel["Quantity_Sold"].fillna(0.0)
    panel = panel.drop(columns=["Quantity_Sold"])

    panel = panel.sort_values(
        ["StockCode", "Date"]
    ).reset_index(drop=True)

    # Historical features use past observations only.
    grouped = panel.groupby("StockCode", sort=False)["Demand"]

    for lag in [1, 7, 14, 28]:
        panel[f"Lag{lag}"] = grouped.shift(lag)

    shifted = grouped.shift(1)

    for window in [7, 28]:
        panel[f"RollingMean{window}"] = (
            shifted.groupby(panel["StockCode"])
            .transform(
                lambda series: series.rolling(
                    window=window,
                    min_periods=1,
                ).mean()
            )
        )

    panel["Month"] = panel["Date"].dt.month
    panel["DayOfWeek"] = panel["Date"].dt.day_of_week
    panel["IsWeekend"] = (
        panel["DayOfWeek"] >= 5
    ).astype(int)

    # Check evaluation boundaries.
    if EVALUATION_END > panel["Date"].max():
        raise ValueError(
            "Evaluation end exceeds available dataset dates."
        )

    results = []
    fold_summaries = []

    print("UCI ONLINE RETAIL II EXTERNAL VALIDATION")
    print("----------------------------------------")
    print("Country scope: United Kingdom")
    print("Selected products:", len(products))
    print("Selection cutoff:", SELECTION_CUTOFF.date())
    print("Minimum active dates:", ACTIVITY_THRESHOLD)
    print("Daily panel rows:", len(panel))
    print("Evaluation:", EVALUATION_START.date(),
          "to", EVALUATION_END.date())
    print("Forecast horizon:", FORECAST_DAYS)
    print("Folds:", len(ORIGINS))
    print()

    for fold_number, origin in enumerate(ORIGINS, start=1):
        forecast_end = origin + pd.Timedelta(
            days=FORECAST_DAYS - 1
        )

        if forecast_end > EVALUATION_END:
            raise ValueError(
                f"Fold {fold_number} exceeds evaluation end."
            )

        training = panel[
            panel["Date"] < origin
        ].copy()

        if training.empty:
            raise ValueError(
                f"No training data before {origin.date()}."
            )

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "product",
                    OneHotEncoder(handle_unknown="ignore"),
                    CATEGORICAL_FEATURES,
                ),
                (
                    "numeric",
                    SimpleImputer(strategy="median"),
                    NUMERIC_FEATURES,
                ),
            ]
        )

        model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=160,
                        max_depth=16,
                        min_samples_leaf=2,
                        random_state=SEED,
                        n_jobs=1,
                    ),
                ),
            ]
        )

        model.fit(
            training[FEATURES],
            training["Demand"],
        )

        rf_history = make_history(panel, origin)
        baseline_history = make_history(panel, origin)

        fold_predictions = []

        for date in pd.date_range(
            origin,
            forecast_end,
            freq="D",
        ):
            future_rows = [
                make_features(date, stock_code, rf_history)
                for stock_code in products
            ]

            future = pd.DataFrame(future_rows)

            rf_values = np.maximum(
                model.predict(future[FEATURES]),
                0,
            )

            baseline_values = []

            for stock_code in products:
                previous = baseline_history[stock_code].get(
                    date - pd.Timedelta(days=7),
                    0.0,
                )

                baseline_values.append(
                    max(0.0, float(previous))
                )

            actual_day = panel[
                panel["Date"] == date
            ][["StockCode", "Demand"]]

            actual_lookup = dict(
                zip(
                    actual_day["StockCode"],
                    actual_day["Demand"],
                )
            )

            for index, stock_code in enumerate(products):
                actual = float(actual_lookup[stock_code])

                fold_predictions.append(
                    {
                        "Fold": fold_number,
                        "Date": date,
                        "StockCode": stock_code,
                        "Actual": actual,
                        "Seasonal_Naive": baseline_values[index],
                        "Random_Forest": float(rf_values[index]),
                    }
                )

                # Recursive forecasts use predictions, never future actuals.
                rf_history[stock_code][date] = float(
                    rf_values[index]
                )

                baseline_history[stock_code][date] = float(
                    baseline_values[index]
                )

        fold_frame = pd.DataFrame(fold_predictions)
        results.append(fold_frame)

        print(
            f"Fold {fold_number}: "
            f"{origin.date()} to {forecast_end.date()} | "
            f"Training rows: {len(training)} | "
            f"Scored observations: {len(fold_frame)}"
        )

    predictions = pd.concat(results, ignore_index=True)

    expected_observations = (
        len(products) * FORECAST_DAYS * len(ORIGINS)
    )

    if len(predictions) != expected_observations:
        raise ValueError(
            f"Expected {expected_observations} predictions, "
            f"found {len(predictions)}."
        )

    predictions.to_csv(
        TABLES / "uci_external_validation_predictions.csv",
        index=False,
    )

    # Pooled model metrics.
    overall_metrics = []

    for model_name, column in [
        ("Seasonal naive baseline", "Seasonal_Naive"),
        ("Random Forest", "Random_Forest"),
    ]:
        metrics = calculate_metrics(
            predictions["Actual"],
            predictions[column],
        )

        metrics["Model"] = model_name
        overall_metrics.append(metrics)

    metrics_frame = pd.DataFrame(overall_metrics)[
        [
            "Model",
            "MAE",
            "RMSE",
            "WAPE_percent",
            "Observations",
        ]
    ]

    # Separate metrics for every fold.
    for fold_number, fold_frame in predictions.groupby("Fold"):
        for model_name, column in [
            ("Seasonal naive baseline", "Seasonal_Naive"),
            ("Random Forest", "Random_Forest"),
        ]:
            metrics = calculate_metrics(
                fold_frame["Actual"],
                fold_frame[column],
            )

            metrics["Fold"] = int(fold_number)
            metrics["Model"] = model_name
            fold_summaries.append(metrics)

    fold_metrics = pd.DataFrame(fold_summaries)[
        [
            "Fold",
            "Model",
            "MAE",
            "RMSE",
            "WAPE_percent",
            "Observations",
        ]
    ]

    metrics_frame.to_csv(
        TABLES / "uci_external_validation_metrics.csv",
        index=False,
    )

    fold_metrics.to_csv(
        TABLES / "uci_external_validation_fold_metrics.csv",
        index=False,
    )

    audit = {
        "dataset": "UCI Online Retail II",
        "country_scope": "United Kingdom",
        "selection_cutoff": SELECTION_CUTOFF.date().isoformat(),
        "minimum_active_dates": ACTIVITY_THRESHOLD,
        "selected_products": len(products),
        "evaluation_start": EVALUATION_START.date().isoformat(),
        "evaluation_end": EVALUATION_END.date().isoformat(),
        "forecast_horizon_days": FORECAST_DAYS,
        "folds": len(ORIGINS),
        "daily_panel_rows": int(len(panel)),
        "product_day_panel_cells_filled_with_zero": int(
            panel["Demand"].eq(0).sum()
        ),
        "zero_treatment": (
            "Product-day panel cells without transaction records "
            "are treated as zero recorded sales. This does not "
            "confirm product availability, store opening status, "
            "or absence of unmet demand."
        ),
        "recursive_forecasting": True,
        "future_actuals_used_as_forecast_inputs": False,
        "scored_observations": int(len(predictions)),
    }

    with open(
        TABLES / "uci_external_validation_audit.json",
        "w",
    ) as file:
        json.dump(audit, file, indent=4)

    print("\nPOOLED EXTERNAL VALIDATION RESULTS")
    print(metrics_frame.to_string(index=False))

    print("\nFOLD RESULTS")
    print(fold_metrics.to_string(index=False))

    print("\nSaved external-validation files:")
    print("uci_external_selected_products.csv")
    print("uci_external_validation_predictions.csv")
    print("uci_external_validation_metrics.csv")
    print("uci_external_validation_fold_metrics.csv")
    print("uci_external_validation_audit.json")


if __name__ == "__main__":
    main()
