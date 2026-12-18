from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs" / "cleaned_sales_with_features.csv"
TABLES = ROOT / "outputs" / "tables"

SEED = 42
FORECAST_DAYS = 30

ORIGINS = [
    pd.Timestamp("2025-08-04"),
    pd.Timestamp("2025-09-03"),
    pd.Timestamp("2025-10-03"),
    pd.Timestamp("2025-11-02"),
    pd.Timestamp("2025-12-02"),
]

CATEGORICAL_FEATURES = ["Item", "Category"]

NUMERIC_FEATURES = [
    "Month",
    "DayOfWeek",
    "IsWeekend",
    "IsSchoolSession",
    "IsExamSeason",
    "IsDiwaliSeasonProxy",
    "IsSummerSlowSeason",
    "Lag1",
    "Lag7",
    "Lag14",
    "Lag28",
    "RollingMean7",
    "RollingMean28",
]

ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def calendar_features(date):
    month = date.month

    return {
        "Month": month,
        "DayOfWeek": date.day_of_week,
        "IsWeekend": int(date.day_of_week >= 5),
        "IsSchoolSession": int(month in [4, 7]),
        "IsExamSeason": int(month in [2, 3, 9]),
        "IsDiwaliSeasonProxy": int(month in [10, 11]),
        "IsSummerSlowSeason": int(month in [5, 6]),
    }


def historical_features(date, item, category, history):
    values = history[item]
    row = {
        "Item": item,
        "Category": category,
    }

    row.update(calendar_features(date))

    for lag in [1, 7, 14, 28]:
        previous_date = date - pd.Timedelta(days=lag)
        value = values.get(previous_date, np.nan)
        row[f"Lag{lag}"] = value

    for window in [7, 28]:
        previous_dates = pd.date_range(
            end=date - pd.Timedelta(days=1),
            periods=window,
            freq="D",
        )
        previous_values = [
            values.get(previous_date, np.nan)
            for previous_date in previous_dates
        ]
        valid_values = [
            value for value in previous_values
            if pd.notna(value)
        ]
        row[f"RollingMean{window}"] = (
            float(np.mean(valid_values)) if valid_values else np.nan
        )

    return row


def seasonal_naive_forecast(date, item, history):
    values = history[item]

    # Prefer demand from exactly seven days earlier.
    exact_lag = values.get(date - pd.Timedelta(days=7), np.nan)

    if pd.notna(exact_lag):
        return max(0.0, float(exact_lag))

    # If that date is unknown, use the most recent available
    # same-weekday observation within the previous 28 days.
    for lag in [14, 21, 28]:
        value = values.get(date - pd.Timedelta(days=lag), np.nan)
        if pd.notna(value):
            return max(0.0, float(value))

    # No usable same-weekday observation was available.
    return 0.0


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))
    denominator = np.sum(np.abs(actual))
    wape = (
        np.sum(np.abs(errors)) / denominator * 100
        if denominator > 0 else np.nan
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_percent": wape,
        "Observations": len(actual),
    }


def main():
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {INPUT}"
        )

    TABLES.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(INPUT, parse_dates=["Date"])

    required = {
        "Date", "Item", "Category", "Quantity_Sold"
    }
    missing_columns = required - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if data.duplicated(["Date", "Item"]).any():
        raise ValueError(
            "Duplicate Date-Item records found. Resolve them before evaluation."
        )

    data["Quantity_Sold"] = pd.to_numeric(
        data["Quantity_Sold"], errors="raise"
    )

    if (data["Quantity_Sold"] < 0).any():
        raise ValueError("Negative demand values were found.")

    products = (
        data[["Item", "Category"]]
        .drop_duplicates()
        .sort_values("Item")
        .reset_index(drop=True)
    )

    if products["Item"].nunique() != 25:
        raise ValueError(
            f"Expected 25 products, found {products['Item'].nunique()}."
        )

    start_date = data["Date"].min()
    end_date = data["Date"].max()

    dates = pd.date_range(start_date, end_date, freq="D")
    recorded_dates = set(data["Date"].unique())

    calendar = pd.DataFrame({"Date": dates})
    panel = calendar.merge(products, how="cross")
    panel = panel.merge(
        data[["Date", "Item", "Quantity_Sold"]],
        on=["Date", "Item"],
        how="left",
        validate="one_to_one",
    )

    # On dates with recorded shop activity, absent product rows
    # are treated as zero. Entirely missing dates remain unknown.
    recorded_mask = panel["Date"].isin(recorded_dates)
    panel.loc[
        recorded_mask & panel["Quantity_Sold"].isna(),
        "Quantity_Sold",
    ] = 0

    panel = panel.rename(
        columns={"Quantity_Sold": "Demand"}
    ).sort_values(["Item", "Date"]).reset_index(drop=True)

    # Construct historical features using past observations only.
    grouped = panel.groupby("Item", sort=False)["Demand"]

    for lag in [1, 7, 14, 28]:
        panel[f"Lag{lag}"] = grouped.shift(lag)

    shifted = grouped.shift(1)

    for window in [7, 28]:
        panel[f"RollingMean{window}"] = (
            shifted.groupby(panel["Item"])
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
    panel["IsSchoolSession"] = (
        panel["Month"].isin([4, 7])
    ).astype(int)
    panel["IsExamSeason"] = (
        panel["Month"].isin([2, 3, 9])
    ).astype(int)
    panel["IsDiwaliSeasonProxy"] = (
        panel["Month"].isin([10, 11])
    ).astype(int)
    panel["IsSummerSlowSeason"] = (
        panel["Month"].isin([5, 6])
    ).astype(int)

    # Maintain a full daily history for each product.
    def make_history(source):
        result = {}
        for item, group in source.groupby("Item"):
            result[item] = dict(
                zip(group["Date"], group["Demand"])
            )
        return result

    results = []

    print("ROLLING-ORIGIN FORECAST EVALUATION")
    print(f"Products: {len(products)}")
    print(f"Forecast horizon: {FORECAST_DAYS} days")
    print(f"Folds: {len(ORIGINS)}")
    print()

    for fold_number, origin in enumerate(ORIGINS, start=1):
        forecast_end = origin + pd.Timedelta(
            days=FORECAST_DAYS - 1
        )

        training = panel[
            (panel["Date"] < origin)
            & panel["Demand"].notna()
        ].copy()

        if training.empty:
            raise ValueError(
                f"No training observations before {origin.date()}."
            )

        training = training.dropna(subset=ALL_FEATURES)

        if len(training) < 100:
            raise ValueError(
                f"Insufficient training rows in fold {fold_number}: "
                f"{len(training)}"
            )

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "categories",
                    OneHotEncoder(handle_unknown="ignore"),
                    CATEGORICAL_FEATURES,
                ),
                (
                    "numbers",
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
            training[ALL_FEATURES],
            training["Demand"],
        )

        # Each model gets its own recursive history.
        rf_history = make_history(
            panel[panel["Date"] < origin]
        )
        baseline_history = make_history(
            panel[panel["Date"] < origin]
        )

        fold_predictions = []

        for date in pd.date_range(
            origin, forecast_end, freq="D"
        ):
            future_rows = []

            for product in products.itertuples(index=False):
                future_rows.append(
                    historical_features(
                        date,
                        product.Item,
                        product.Category,
                        rf_history,
                    )
                )

            future_features = pd.DataFrame(future_rows)
            rf_predictions = model.predict(
                future_features[ALL_FEATURES]
            )
            rf_predictions = np.maximum(rf_predictions, 0)

            baseline_predictions = [
                seasonal_naive_forecast(
                    date,
                    product.Item,
                    baseline_history,
                )
                for product in products.itertuples(index=False)
            ]

            # Score only where actual demand is known.
            actual_day = panel[
                panel["Date"] == date
            ][["Item", "Demand"]]

            actual_lookup = dict(
                zip(actual_day["Item"], actual_day["Demand"])
            )

            for index, product in enumerate(
                products.itertuples(index=False)
            ):
                actual = actual_lookup.get(
                    product.Item, np.nan
                )

                if pd.notna(actual):
                    fold_predictions.append(
                        {
                            "Fold": fold_number,
                            "Date": date,
                            "Item": product.Item,
                            "Actual": float(actual),
                            "Seasonal_Naive": float(
                                baseline_predictions[index]
                            ),
                            "Random_Forest": float(
                                rf_predictions[index]
                            ),
                        }
                    )

                # Add predictions, not actual future demand,
                # to each model's recursive history.
                rf_history[product.Item][date] = float(
                    rf_predictions[index]
                )
                baseline_history[product.Item][date] = float(
                    baseline_predictions[index]
                )

        if not fold_predictions:
            raise ValueError(
                f"No scoreable observations in fold {fold_number}."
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

    all_metrics = []
    for model_name, prediction_column in [
        ("Seasonal naive baseline", "Seasonal_Naive"),
        ("Random Forest", "Random_Forest"),
    ]:
        metrics = calculate_metrics(
            predictions["Actual"],
            predictions[prediction_column],
        )
        metrics["Model"] = model_name
        all_metrics.append(metrics)

    metrics_frame = pd.DataFrame(all_metrics)[
        ["Model", "MAE", "RMSE", "WAPE_percent", "Observations"]
    ]

    fold_metrics = []
    for fold_number, fold_frame in predictions.groupby("Fold"):
        for model_name, prediction_column in [
            ("Seasonal naive baseline", "Seasonal_Naive"),
            ("Random Forest", "Random_Forest"),
        ]:
            metrics = calculate_metrics(
                fold_frame["Actual"],
                fold_frame[prediction_column],
            )
            metrics["Fold"] = fold_number
            metrics["Model"] = model_name
            fold_metrics.append(metrics)

    fold_metrics_frame = pd.DataFrame(fold_metrics)

    metrics_frame.to_csv(
        TABLES / "rolling_origin_model_metrics.csv",
        index=False,
    )
    fold_metrics_frame.to_csv(
        TABLES / "rolling_origin_fold_metrics.csv",
        index=False,
    )
    predictions.to_csv(
        TABLES / "rolling_origin_predictions.csv",
        index=False,
    )

    print("\nPOOLED ROLLING-ORIGIN RESULTS")
    print(metrics_frame.to_string(index=False))

    print("\nSaved:")
    print("outputs/tables/rolling_origin_model_metrics.csv")
    print("outputs/tables/rolling_origin_fold_metrics.csv")
    print("outputs/tables/rolling_origin_predictions.csv")


if __name__ == "__main__":
    main()
