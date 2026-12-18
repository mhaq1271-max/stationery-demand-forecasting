from pathlib import Path
import math

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "stationery_sales_2024_2025.csv"
OUTPUTS = ROOT / "outputs"
TABLES = OUTPUTS / "tables"

st.set_page_config(
    page_title="Stationery Demand Planner",
    page_icon="📚",
    layout="wide",
)
st.title("📚 Stationery Shop Demand Forecasting & Restock Planner")
st.caption(
    "Academic demonstration using synthetic 2024–2025 sales data. "
    "Forecasts are estimates, not guaranteed sales or current live predictions."
)

# Load source data and outputs created by the three pipeline scripts.
df = pd.read_csv(DATA, parse_dates=["Date"])
monthly = pd.read_csv(TABLES / "monthly_sales_summary.csv")
metrics = pd.read_csv(TABLES / "model_metrics.csv")
forecast = pd.read_csv(TABLES / "30_day_demand_forecast.csv", parse_dates=["Date"])
restock = pd.read_csv(TABLES / "restock_recommendations.csv")

forecast_start = forecast["Date"].min().strftime("%d %b %Y")
forecast_end = forecast["Date"].max().strftime("%d %b %Y")
history_end = df["Date"].max().strftime("%d %b %Y")
st.caption(
    f"Forecast horizon: {forecast_start} to {forecast_end}, generated after the "
    f"last available dataset date ({history_end}). This is a historical dataset-based "
    "forecast, not a live forecast for today's date."
)

with st.sidebar:
    st.header("Filters")
    categories = sorted(df["Category"].unique())
    selected_categories = st.multiselect(
        "Category", categories, default=categories
    )
    available_items = sorted(
        df.loc[df["Category"].isin(selected_categories), "Item"].unique()
    )
    selected_items = st.multiselect(
        "Items for forecast chart", available_items, default=available_items[:5]
    )

view = df[df["Category"].isin(selected_categories)]
col1, col2, col3 = st.columns(3)
col1.metric("Total revenue", f"₹{view['Revenue_INR'].sum():,.0f}")
col2.metric("Units sold", f"{view['Quantity_Sold'].sum():,.0f}")
col3.metric("Products", f"{view['Item'].nunique()}")

st.subheader("Monthly revenue")
monthly_view = (
    view.groupby(view["Date"].dt.to_period("M"))["Revenue_INR"]
    .sum()
    .reset_index()
)
monthly_view["Month"] = monthly_view["Date"].astype(str)
st.plotly_chart(
    px.line(monthly_view, x="Month", y="Revenue_INR", markers=True,
            title="Revenue by month"),
    width="stretch",
)

left, right = st.columns(2)
with left:
    st.subheader("Top-selling items")
    top_items = (
        view.groupby("Item")["Quantity_Sold"].sum()
        .nlargest(10).sort_values().reset_index()
    )
    st.plotly_chart(
        px.bar(top_items, x="Quantity_Sold", y="Item", orientation="h"),
        width="stretch",
    )
with right:
    st.subheader("Category revenue")
    category_revenue = (
        view.groupby("Category")["Revenue_INR"].sum().reset_index()
    )
    st.plotly_chart(
        px.bar(category_revenue, x="Category", y="Revenue_INR"),
        width="stretch",
    )

st.subheader("Forecast model evaluation")
st.dataframe(
    metrics.style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}"}),
    width="stretch",
)
st.caption(
    "Evaluation uses rolling one-step-ahead predictions over the final 90 days. "
    "For each test date, lag features use observations available before that date. "
    "The baseline uses demand from seven days earlier."
)

st.subheader("30-day item-level demand forecast")
filtered_forecast = forecast[forecast["Item"].isin(selected_items)]
if not filtered_forecast.empty:
    st.plotly_chart(
        px.line(filtered_forecast, x="Date", y="Forecast_Quantity", color="Item"),
        width="stretch",
    )
else:
    st.info("Select at least one item in the sidebar to display its forecast.")

st.subheader("Restock calculator")
st.caption(
    "The calculator uses the next 30 days as its demand-planning horizon. "
    "Your on-hand stock is deducted from forecast demand plus safety stock. "
    "Supplier lead time affects the safety-stock estimate; it does not change "
    "the 30-day forecast horizon. The default exported table assumes zero "
    "current stock and a seven-day lead time."
)
item = st.selectbox("Choose an item", sorted(df["Item"].unique()))
stock_input = st.number_input(
    "Actual on-hand quantity for this item", min_value=0, value=0, step=1
)
lead_input = st.number_input(
    "Supplier lead time for this item (days)",
    min_value=1, max_value=60, value=7, step=1,
)
item_history = (
    df[df["Item"] == item]
    .groupby("Date")["Quantity_Sold"].sum()
    .asfreq("D", fill_value=0)
)
recent_daily_demand = item_history.tail(90)
daily_std = float(recent_daily_demand.std()) if len(recent_daily_demand) > 1 else 0.0
item_forecast = forecast.loc[forecast["Item"] == item, "Forecast_Quantity"]
expected_demand = float(item_forecast.sum())
safety_stock = math.ceil(1.65 * daily_std * math.sqrt(lead_input))
recommended_order = max(
    0, math.ceil(expected_demand + safety_stock - stock_input)
)
metric_a, metric_b, metric_c = st.columns(3)
metric_a.metric("30-day forecast demand", f"{expected_demand:.1f}")
metric_b.metric("Estimated safety stock", f"{safety_stock} units")
metric_c.metric("Suggested order quantity", f"{recommended_order} units")

st.subheader("Default restock recommendations")
st.dataframe(restock, width="stretch")
st.download_button(
    "Download restock recommendations CSV",
    restock.to_csv(index=False).encode("utf-8"),
    "restock_recommendations.csv",
    "text/csv",
)
st.download_button(
    "Download 30-day forecast CSV",
    forecast.to_csv(index=False).encode("utf-8"),
    "30_day_demand_forecast.csv",
    "text/csv",
)
st.info(
    "Limitations: synthetic historical data; simplified seasonal month proxies; "
    "no live stock, purchase orders, supplier constraints, holidays or external "
    "market data. Review suggestions before placing an order."
)
