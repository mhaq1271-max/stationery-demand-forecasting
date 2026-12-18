from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "outputs" / "cleaned_sales_with_features.csv"
PREDICTIONS_PATH = ROOT / "outputs" / "tables" / "h2_feature_ablation_predictions.csv"

OUTPUT_DIR = ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)

# Explicit illustrative assumptions
LEAD_TIME = 7
REVIEW_PERIOD = 1
SERVICE_Z = 1.645
ANNUAL_HOLDING_RATE = 0.20
ORDERING_COST_INR = 25.0
SEED = 42

def load_inputs():
    data = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    predictions = pd.read_csv(PREDICTIONS_PATH, parse_dates=["Date"])

    required_data = {
        "Date", "Item", "Quantity_Sold",
        "Unit_Price_INR", "Unit_Cost_INR"
    }
    required_predictions = {
        "Fold", "Date", "Item", "Actual", "RF_With_Calendar"
    }

    if not required_data.issubset(data.columns):
        raise ValueError(
            f"Missing dataset columns: {required_data - set(data.columns)}"
        )

    if not required_predictions.issubset(predictions.columns):
        raise ValueError(
            f"Missing prediction columns: "
            f"{required_predictions - set(predictions.columns)}"
        )

    return data, predictions


def get_complete_folds(predictions):
    complete = []

    for fold, part in predictions.groupby("Fold"):
        dates = sorted(part["Date"].unique())
        items = part["Item"].nunique()

        if len(dates) == 30 and len(part) == 750 and items == 25:
            if part.groupby("Date")["Item"].nunique().eq(25).all():
                complete.append(int(fold))

    if len(complete) < 2:
        raise ValueError(
            "Fewer than two complete 30-day folds were found. "
            "Check the H2 prediction file."
        )

    return complete


def historical_demand_statistics(data, item, fold_start):
    # Use the 56 calendar days before the fold begins.
    start = fold_start - pd.Timedelta(days=56)
    recent = data[
        (data["Date"] >= start) &
        (data["Date"] < fold_start)
    ].copy()

    # A fully missing date is not treated as zero demand.
    recorded_dates = sorted(recent["Date"].unique())

    if len(recorded_dates) < 14:
        raise ValueError(
            f"Insufficient historical observations for {item} "
            f"before {fold_start.date()}."
        )

    item_sales = recent[recent["Item"] == item].groupby("Date")[
        "Quantity_Sold"
    ].sum()

    # On dates when the dataset records sales, an absent product row
    # is treated as zero under the project's primary data treatment.
    daily = item_sales.reindex(recorded_dates, fill_value=0).astype(float)

    mean_demand = float(daily.mean())
    std_demand = float(daily.std(ddof=1))

    return mean_demand, std_demand


def simulate_policy(
    actual,
    forecasts,
    mean_demand,
    std_demand,
    unit_cost,
    unit_margin,
    policy
):
    n_days = len(actual)

    safety_stock = SERVICE_Z * std_demand * np.sqrt(LEAD_TIME)

    fixed_reorder_point = (
        mean_demand * LEAD_TIME + safety_stock
    )
    fixed_order_up_to = (
        mean_demand * (LEAD_TIME + REVIEW_PERIOD) + safety_stock
    )

    # Both policies begin with exactly the same inventory.
    inventory = int(np.ceil(fixed_order_up_to))
    initial_inventory = inventory

    # Orders scheduled to arrive on a future simulation day.
    pipeline = {}

    holding_cost = 0.0
    stockout_cost = 0.0
    ordering_cost = 0.0
    order_count = 0
    total_lost_units = 0.0

    for day in range(n_days):

        # Receive orders due today.
        arriving = pipeline.pop(day, 0.0)
        inventory += arriving

        inventory_position = inventory + sum(pipeline.values())

        # Do not place orders that cannot arrive inside the test period.
        if day + LEAD_TIME < n_days:

            if policy == "Fixed reorder point":
                reorder_point = fixed_reorder_point
                order_up_to = fixed_order_up_to

            elif policy == "Forecast-based":
                lead_forecast = float(
                    np.maximum(
                        forecasts[day:day + LEAD_TIME], 0
                    ).sum()
                )

                target_forecast = float(
                    np.maximum(
                        forecasts[
                            day:day + LEAD_TIME + REVIEW_PERIOD
                        ],
                        0
                    ).sum()
                )

                reorder_point = lead_forecast + safety_stock
                order_up_to = target_forecast + safety_stock

            else:
                raise ValueError(f"Unknown policy: {policy}")

            if inventory_position <= reorder_point:
                order_quantity = max(
                    0,
                    int(np.ceil(order_up_to - inventory_position))
                )

                if order_quantity > 0:
                    arrival_day = day + LEAD_TIME
                    pipeline[arrival_day] = (
                        pipeline.get(arrival_day, 0.0) + order_quantity
                    )

                    inventory_position += order_quantity
                    ordering_cost += ORDERING_COST_INR
                    order_count += 1

        # Meet demand from available inventory.
        demand = max(float(actual[day]), 0.0)
        fulfilled = min(float(inventory), demand)
        lost = demand - fulfilled

        inventory -= fulfilled
        total_lost_units += lost

        # Lost sales are valued at the estimated gross margin per unit.
        stockout_cost += lost * unit_margin

        # Daily holding cost is based on closing inventory.
        holding_cost += (
            inventory * unit_cost *
            ANNUAL_HOLDING_RATE / 365
        )

    total_cost = holding_cost + stockout_cost + ordering_cost

    return {
        "Initial_Inventory": initial_inventory,
        "Ending_Inventory": inventory,
        "Holding_Cost_INR": holding_cost,
        "Stockout_Cost_INR": stockout_cost,
        "Ordering_Cost_INR": ordering_cost,
        "Total_Cost_INR": total_cost,
        "Orders_Placed": order_count,
        "Lost_Units": total_lost_units,
    }


def main():
    data, predictions = load_inputs()

    data["Quantity_Sold"] = pd.to_numeric(
        data["Quantity_Sold"], errors="raise"
    )
    data["Unit_Cost_INR"] = pd.to_numeric(
        data["Unit_Cost_INR"], errors="raise"
    )
    data["Unit_Price_INR"] = pd.to_numeric(
        data["Unit_Price_INR"], errors="raise"
    )

    predictions["Actual"] = pd.to_numeric(
        predictions["Actual"], errors="raise"
    )
    predictions["RF_With_Calendar"] = pd.to_numeric(
        predictions["RF_With_Calendar"], errors="raise"
    )

    if predictions[
        ["Actual", "RF_With_Calendar"]
    ].isna().any().any():
        raise ValueError("Missing actual or forecast values in H2 predictions.")

    complete_folds = get_complete_folds(predictions)
    print("H3 RESTOCKING COST SIMULATION")
    print("Complete folds used:", complete_folds)
    print("Lead time:", LEAD_TIME, "days")
    print("Service-level z value:", SERVICE_Z)
    print("Annual holding rate:", ANNUAL_HOLDING_RATE)
    print("Ordering cost per order: INR", ORDERING_COST_INR)

    # Financial assumptions are estimated separately for each fold
    # using only the 56 calendar days before that fold begins.
    results = []

    for fold in complete_folds:
        fold_data = predictions[
            predictions["Fold"] == fold
        ].copy()

        fold_start = fold_data["Date"].min()

        financial_history = data[
            (data["Date"] >= fold_start - pd.Timedelta(days=56)) &
            (data["Date"] < fold_start)
        ].copy()

        financial_history["Gross_Margin"] = (
            financial_history["Unit_Price_INR"] -
            financial_history["Unit_Cost_INR"]
        )

        fold_item_costs = financial_history.groupby("Item").agg(
            Unit_Cost=("Unit_Cost_INR", "mean"),
            Unit_Margin=("Gross_Margin", "mean")
        )

        missing_financial_items = (
            set(fold_data["Item"].unique()) - set(fold_item_costs.index)
        )
        if missing_financial_items:
            raise ValueError(
                f"Missing historical financial data for: "
                f"{sorted(missing_financial_items)} in fold {fold}."
            )

        for item in sorted(fold_data["Item"].unique()):
            item_data = (
                fold_data[fold_data["Item"] == item]
                .sort_values("Date")
            )

            actual = item_data["Actual"].to_numpy(dtype=float)
            forecasts = item_data[
                "RF_With_Calendar"
            ].to_numpy(dtype=float)

            if len(actual) != 30:
                raise ValueError(
                    f"Unexpected number of days for {item}, fold {fold}."
                )

            mean_demand, std_demand = historical_demand_statistics(
                data, item, fold_start
            )

            unit_cost = float(fold_item_costs.loc[item, "Unit_Cost"])
            unit_margin = max(
                0.0, float(fold_item_costs.loc[item, "Unit_Margin"])
            )

            for policy in [
                "Fixed reorder point",
                "Forecast-based"
            ]:
                outcome = simulate_policy(
                    actual=actual,
                    forecasts=forecasts,
                    mean_demand=mean_demand,
                    std_demand=std_demand,
                    unit_cost=unit_cost,
                    unit_margin=unit_margin,
                    policy=policy
                )

                results.append({
                    "Fold": fold,
                    "Item": item,
                    "Policy": policy,
                    "Historical_Mean_Daily_Demand": mean_demand,
                    "Historical_Std_Daily_Demand": std_demand,
                    "Unit_Cost_INR": unit_cost,
                    "Estimated_Unit_Gross_Margin_INR": unit_margin,
                    **outcome
                })

    results_df = pd.DataFrame(results)

    results_path = TABLE_DIR / "h3_restock_cost_simulation.csv"
    results_df.to_csv(results_path, index=False)

    # Average each product's cost across the same selected folds.
    paired = results_df.pivot_table(
        index="Item",
        columns="Policy",
        values="Total_Cost_INR",
        aggfunc="mean"
    ).dropna()

    fixed = paired["Fixed reorder point"]
    forecast = paired["Forecast-based"]

    if len(paired) < 5:
        raise ValueError("Too few paired products for the H3 test.")

    test = wilcoxon(
        fixed,
        forecast,
        alternative="greater",
        zero_method="wilcox",
        method="auto"
    )

    paired_output = paired.reset_index()
    paired_output["Cost_Saving_INR"] = (
        paired_output["Fixed reorder point"] -
        paired_output["Forecast-based"]
    )
    paired_output.to_csv(
        TABLE_DIR / "h3_product_level_cost_comparison.csv",
        index=False
    )

    component_summary = (
        results_df.groupby("Policy")[
            [
                "Holding_Cost_INR",
                "Stockout_Cost_INR",
                "Ordering_Cost_INR",
                "Total_Cost_INR",
                "Orders_Placed",
                "Lost_Units",
                "Ending_Inventory"
            ]
        ].sum().reset_index()
    )

    component_summary.to_csv(
        TABLE_DIR / "h3_cost_component_summary.csv",
        index=False
    )

    fixed_total = float(fixed.sum())
    forecast_total = float(forecast.sum())

    saving_percent = (
        (fixed_total - forecast_total) / fixed_total * 100
        if fixed_total > 0 else 0.0
    )

    result = {
        "Hypothesis": (
            "Forecast-based restocking has lower simulated total "
            "inventory cost than a fixed reorder-point policy."
        ),
        "Null_Hypothesis": (
            "Forecast-based restocking does not have lower "
            "simulated total cost."
        ),
        "Alternative_Hypothesis": (
            "Forecast-based restocking has lower simulated total cost."
        ),
        "Alpha": 0.05,
        "Test": "Paired Wilcoxon signed-rank test",
        "Alternative": "Fixed policy cost greater than forecast policy cost",
        "Complete_Folds_Used": complete_folds,
        "Products_Compared": int(len(paired)),
        "Mean_Fixed_Cost_Per_Product_INR": float(fixed.mean()),
        "Mean_Forecast_Cost_Per_Product_INR": float(forecast.mean()),
        "Sum_Fixed_Product_Average_Costs_INR": fixed_total,
        "Sum_Forecast_Product_Average_Costs_INR": forecast_total,
        "Percentage_Cost_Reduction": float(saving_percent),
        "Wilcoxon_Statistic": float(test.statistic),
        "P_Value": float(test.pvalue),
        "Decision": (
            "Reject H0" if test.pvalue < 0.05
            else "Fail to reject H0"
        ),
        "Assumptions": {
            "Lead_Time_Days": LEAD_TIME,
            "Daily_Review": True,
            "Service_Level_Z": SERVICE_Z,
            "Annual_Holding_Rate": ANNUAL_HOLDING_RATE,
            "Ordering_Cost_INR": ORDERING_COST_INR,
            "Stockout_Cost": "Estimated lost gross margin",
            "Initial_Inventory": (
                "Same fixed-policy order-up-to quantity for both policies"
            ),
            "Missing_Product_Rows": (
                "Zero demand on recorded dates under the primary treatment"
            ),
            "Fully_Missing_Dates": (
                "Excluded by using only complete test folds"
            ),
            "Terminal_Inventory": (
                "Reported but no terminal salvage or disposal value assumed"
            )
        },
        "Interpretation_Limit": (
            "This is an assumption-based simulation on synthetic data, "
            "not evidence of actual store savings."
        )
    }

    result_path = OUTPUT_DIR / "h3_hypothesis_test_results.json"
    result_path.write_text(json.dumps(result, indent=4))

    print("\nCOST COMPONENT SUMMARY")
    print(component_summary.to_string(index=False))

    print("\nPAIRED PRODUCT COST COMPARISON")
    print("Products compared:", len(paired))
    print("Mean fixed-policy cost per product: INR", round(fixed.mean(), 2))
    print("Mean forecast-policy cost per product: INR", round(forecast.mean(), 2))
    print("Estimated cost reduction:", round(saving_percent, 2), "%")

    print("\nH3 WILCOXON TEST")
    print("Statistic:", test.statistic)
    print("P-value:", test.pvalue)
    print("Decision:", result["Decision"])

    print("\nSaved H3 outputs:")
    print(results_path.relative_to(ROOT))
    print((TABLE_DIR / "h3_product_level_cost_comparison.csv").relative_to(ROOT))
    print((TABLE_DIR / "h3_cost_component_summary.csv").relative_to(ROOT))
    print(result_path.relative_to(ROOT))


if __name__ == "__main__":
    main()
