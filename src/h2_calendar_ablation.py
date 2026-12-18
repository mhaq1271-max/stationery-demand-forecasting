from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs" / "cleaned_sales_with_features.csv"
TABLES = ROOT / "outputs" / "tables"
OUTPUTS = ROOT / "outputs"

SEED = 42
FORECAST_DAYS = 30
ALPHA = 0.05

ORIGINS = [
    pd.Timestamp("2025-08-04"),
    pd.Timestamp("2025-09-03"),
    pd.Timestamp("2025-10-03"),
    pd.Timestamp("2025-11-02"),
    pd.Timestamp("2025-12-02"),
]

CATEGORICAL_FEATURES = ["Item", "Category"]

CALENDAR_FEATURES = [
    "Month",
    "DayOfWeek",
    "IsWeekend",
    "IsSchoolSession",
    "IsExamSeason",
    "IsDiwaliSeasonProxy",
    "IsSummerSlowSeason",
]

HISTORY_FEATURES = [
    "Lag1",
    "Lag7",
    "Lag14",
    "Lag28",
    "RollingMean7",
    "RollingMean28",
]

WITH_CALENDAR = (
    CATEGORICAL_FEATURES
    + CALENDAR_FEATURES
    + HISTORY_FEATURES
)

WITHOUT_CALENDAR = (
    CATEGORICAL_FEATURES
    + HISTORY_FEATURES
)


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
        row[f"Lag{lag}"] = values.get(previous_date, np.nan)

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
            float(np.mean(valid_values))
            if valid_values else np.nan
        )

    return row


def make_history(source):
    history = {}

    for item, group in source.groupby("Item"):
        history[item] = dict(
            zip(group["Date"], group["Demand"])
        )

    return history


def build_model(numeric_features):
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
                numeric_features,
            ),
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
                    random_state=SEED,
                    n_jobs=1,
                ),
            ),
        ]
    )


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    denominator = np.sum(np.abs(actual))

    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "WAPE_percent": float(
            np.sum(np.abs(errors)) / denominator * 100
        ) if denominator > 0 else np.nan,
        "Observations": int(len(actual)),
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

    missing = required - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if data.duplicated(["Date", "Item"]).any():
        raise ValueError("Duplicate Date-Item records found.")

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

    dates = pd.date_range(
        data["Date"].min(),
        data["Date"].max(),
        freq="D",
    )

    recorded_dates = set(data["Date"].unique())

    calendar = pd.DataFrame({"Date": dates})
    panel = calendar.merge(products, how="cross")

    panel = panel.merge(
        data[["Date", "Item", "Quantity_Sold"]],
        on=["Date", "Item"],
        how="left",
        validate="one_to_one",
    )

    # Same missing-data treatment as the original evaluation.
    recorded_mask = panel["Date"].isin(recorded_dates)

    panel.loc[
        recorded_mask & panel["Quantity_Sold"].isna(),
        "Quantity_Sold",
    ] = 0

    panel = panel.rename(
        columns={"Quantity_Sold": "Demand"}
    ).sort_values(
        ["Item", "Date"]
    ).reset_index(drop=True)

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

    all_predictions = []

    print("H2: CALENDAR FEATURE ABLATION")
    print("Products:", len(products))
    print("Calendar features:", len(CALENDAR_FEATURES))
    print("Folds:", len(ORIGINS))
    print("Forecast horizon:", FORECAST_DAYS, "days")
    print()

    for fold_number, origin in enumerate(ORIGINS, start=1):
        forecast_end = origin + pd.Timedelta(
            days=FORECAST_DAYS - 1
        )

        training = panel[
            (panel["Date"] < origin)
            & panel["Demand"].notna()
        ].copy()

        # Both models use exactly the same training observations.
        training_with = training.dropna(
            subset=WITH_CALENDAR
        )

        training_without = training.dropna(
            subset=WITHOUT_CALENDAR
        )

        if not training_with.index.equals(
            training_without.index
        ):
            raise ValueError(
                "Training observations differ between the two models."
            )

        if len(training_with) < 100:
            raise ValueError(
                f"Insufficient training rows in fold {fold_number}."
            )

        model_with = build_model(
            CALENDAR_FEATURES + HISTORY_FEATURES
        )

        model_without = build_model(HISTORY_FEATURES)

        model_with.fit(
            training_with[WITH_CALENDAR],
            training_with["Demand"],
        )

        model_without.fit(
            training_without[WITHOUT_CALENDAR],
            training_without["Demand"],
        )

        # Separate recursive histories prevent information leakage.
        history_with = make_history(
            panel[panel["Date"] < origin]
        )

        history_without = make_history(
            panel[panel["Date"] < origin]
        )

        fold_predictions = []

        for date in pd.date_range(
            origin,
            forecast_end,
            freq="D",
        ):
            future_rows = [
                historical_features(
                    date,
                    product.Item,
                    product.Category,
                    history_with,
                )
                for product in products.itertuples(index=False)
            ]

            future_frame = pd.DataFrame(future_rows)

            prediction_with = np.maximum(
                model_with.predict(
                    future_frame[WITH_CALENDAR]
                ),
                0,
            )

            future_rows_without = [
                historical_features(
                    date,
                    product.Item,
                    product.Category,
                    history_without,
                )
                for product in products.itertuples(index=False)
            ]

            future_frame_without = pd.DataFrame(
                future_rows_without
            )

            prediction_without = np.maximum(
                model_without.predict(
                    future_frame_without[WITHOUT_CALENDAR]
                ),
                0,
            )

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
                    product.Item,
                    np.nan,
                )

                if pd.notna(actual):
                    fold_predictions.append(
                        {
                            "Fold": fold_number,
                            "Date": date,
                            "Item": product.Item,
                            "Actual": float(actual),
                            "RF_With_Calendar": float(
                                prediction_with[index]
                            ),
                            "RF_Without_Calendar": float(
                                prediction_without[index]
                            ),
                        }
                    )

                history_with[product.Item][date] = float(
                    prediction_with[index]
                )

                history_without[product.Item][date] = float(
                    prediction_without[index]
                )

        fold_frame = pd.DataFrame(fold_predictions)

        if fold_frame.empty:
            raise ValueError(
                f"No scoreable observations in fold {fold_number}."
            )

        all_predictions.append(fold_frame)

        print(
            f"Fold {fold_number}: "
            f"{origin.date()} to {forecast_end.date()} | "
            f"Training rows: {len(training_with)} | "
            f"Scored observations: {len(fold_frame)}"
        )

    predictions = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    if predictions.duplicated(
        ["Fold", "Date", "Item"]
    ).any():
        raise ValueError("Duplicate prediction observations found.")

    if predictions[
        ["Actual", "RF_With_Calendar", "RF_Without_Calendar"]
    ].isna().any().any():
        raise ValueError("Missing paired prediction values found.")

    pooled_metrics = []

    for name, column in [
        ("Random Forest with calendar", "RF_With_Calendar"),
        ("Random Forest without calendar", "RF_Without_Calendar"),
    ]:
        metrics = calculate_metrics(
            predictions["Actual"],
            predictions[column],
        )

        metrics["Model"] = name
        pooled_metrics.append(metrics)

    pooled_frame = pd.DataFrame(pooled_metrics)[
        ["Model", "MAE", "RMSE", "WAPE_percent", "Observations"]
    ]

    fold_metrics = []

    for fold_number, fold_frame in predictions.groupby("Fold"):
        for name, column in [
            ("Random Forest with calendar", "RF_With_Calendar"),
            ("Random Forest without calendar", "RF_Without_Calendar"),
        ]:
            metrics = calculate_metrics(
                fold_frame["Actual"],
                fold_frame[column],
            )

            metrics["Fold"] = int(fold_number)
            metrics["Model"] = name
            fold_metrics.append(metrics)

    fold_metrics_frame = pd.DataFrame(fold_metrics)

    # Compare paired product-level MAE across all five folds.
    predictions["With_Calendar_Error"] = (
        predictions["Actual"]
        - predictions["RF_With_Calendar"]
    ).abs()

    predictions["Without_Calendar_Error"] = (
        predictions["Actual"]
        - predictions["RF_Without_Calendar"]
    ).abs()

    product_errors = (
        predictions.groupby("Item")[
            ["With_Calendar_Error", "Without_Calendar_Error"]
        ]
        .mean()
    )

    if len(product_errors) != 25:
        raise ValueError(
            f"Expected 25 product comparisons, found {len(product_errors)}."
        )

    # Alternative: without-calendar errors are greater.
    # This tests whether including calendar features reduces MAE.
    test_result = wilcoxon(
        product_errors["Without_Calendar_Error"],
        product_errors["With_Calendar_Error"],
        alternative="greater",
    )

    reject_h0 = bool(test_result.pvalue < ALPHA)

    predictions.to_csv(
        TABLES / "h2_feature_ablation_predictions.csv",
        index=False,
    )

    pooled_frame.to_csv(
        TABLES / "h2_feature_ablation_metrics.csv",
        index=False,
    )

    fold_metrics_frame.to_csv(
        TABLES / "h2_feature_ablation_fold_metrics.csv",
        index=False,
    )

    product_errors.to_csv(
        TABLES / "h2_product_level_errors.csv",
    )

    summary = {
        "hypothesis": (
            "Calendar features reduce product-level MAE."
        ),
        "null_hypothesis": (
            "Calendar features do not reduce product-level MAE."
        ),
        "alternative_hypothesis": (
            "Calendar features reduce product-level MAE."
        ),
        "test": "One-sided paired Wilcoxon signed-rank test",
        "significance_level": ALPHA,
        "products_compared": int(len(product_errors)),
        "folds": len(ORIGINS),
        "forecast_days_per_fold": FORECAST_DAYS,
        "calendar_features_removed_in_ablation": CALENDAR_FEATURES,
        "median_mae_with_calendar": float(
            product_errors["With_Calendar_Error"].median()
        ),
        "median_mae_without_calendar": float(
            product_errors["Without_Calendar_Error"].median()
        ),
        "products_where_calendar_model_is_better": int(
            (
                product_errors["With_Calendar_Error"]
                < product_errors["Without_Calendar_Error"]
            ).sum()
        ),
        "products_where_calendar_model_is_worse": int(
            (
                product_errors["With_Calendar_Error"]
                > product_errors["Without_Calendar_Error"]
            ).sum()
        ),
        "wilcoxon_statistic": float(test_result.statistic),
        "p_value": float(test_result.pvalue),
        "decision": (
            "Reject H0" if reject_h0 else "Fail to reject H0"
        ),
        "conclusion": (
            "Evidence supports lower product-level MAE when calendar "
            "features are included."
            if reject_h0
            else "Insufficient evidence that calendar features reduce "
            "product-level MAE."
        ),
        "data_scope": (
            "Synthetic stationery dataset; five rolling-origin folds."
        ),
        "caution": (
            "The Diwali feature is a broad October-November seasonal proxy, "
            "not an exact festival-date indicator. Product-level comparisons "
            "may share common time-related influences."
        ),
    }

    (OUTPUTS / "h2_hypothesis_test_results.json").write_text(
        json.dumps(summary, indent=4)
    )

    print("\nPOOLED H2 MODEL RESULTS")
    print(pooled_frame.to_string(index=False))

    print("\nH2 PAIRED WILCOXON TEST")
    print("Products compared:", len(product_errors))
    print(
        "Median MAE with calendar:",
        round(product_errors["With_Calendar_Error"].median(), 4),
    )
    print(
        "Median MAE without calendar:",
        round(product_errors["Without_Calendar_Error"].median(), 4),
    )
    print(
        "Products where calendar model is better:",
        summary["products_where_calendar_model_is_better"],
    )
    print("Wilcoxon statistic:", test_result.statistic)
    print("P-value:", test_result.pvalue)
    print("Decision:", summary["decision"])

    print("\nSaved H2 outputs:")
    print("outputs/tables/h2_feature_ablation_predictions.csv")
    print("outputs/tables/h2_feature_ablation_metrics.csv")
    print("outputs/tables/h2_feature_ablation_fold_metrics.csv")
    print("outputs/tables/h2_product_level_errors.csv")
    print("outputs/h2_hypothesis_test_results.json")


if __name__ == "__main__":
    main()
