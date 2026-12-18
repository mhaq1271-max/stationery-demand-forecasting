# Stationery Shop Demand Forecasting and Restock Recommendation System

## Project overview
A BCA major-project prototype using a synthetic daily stationery-sales dataset for 2024–2025. It cleans data, creates calendar features, explores sales patterns, compares a seasonal-naive baseline with a Random Forest regressor, forecasts item demand for 30 days, estimates restock quantities, and presents the results in a Streamlit dashboard.

## Important scope and assumptions
- The supplied CSV is **synthetic educational data**, not real shop transaction evidence.
- The dataset has no inventory-on-hand, purchase-order, supplier lead-time, stockout, promotion, or supplier minimum-order columns. The default restock output assumes zero current stock and a seven-day lead time. The dashboard allows illustrative stock and lead-time inputs.
- School-session flags use April and July; exam flags use February, March and September; October/November is a Diwali-season month proxy; May/June is a slow-summer proxy. These are simplified assumptions, not verified holiday calendars.
- The forecast evaluation uses rolling one-step-ahead predictions over the final 90 calendar days: each test date uses actual observations available before that date to construct lag features. This is not a single 90-day-ahead recursive evaluation. A separate five-fold expanding-window rolling-origin evaluation uses recursive forecasts. The baseline uses demand from the same weekday one week earlier (lag 7). Random Forest uses item/category, calendar, lag and rolling-average features.
- The 30-day forecast is recursive and begins on 1 January 2026, immediately after the dataset ends on 31 December 2025. It is a historical dataset-based demonstration, not a live forecast for the current date. Forecasts and restock quantities are estimates, not guarantees or automatic purchase orders. Inventory-cost simulation results are assumption-based, not proven commercial savings. External validation uses a separate retail dataset and is reported independently.

## Folder structure
- `data/`: source CSV
- `src/clean_data.py`: data cleaning and feature engineering
- `src/analyze_data.py`: summary tables and exploratory charts
- `src/forecast_and_restock.py`: model evaluation, 30-day forecast and restock estimates
- `src/validate_outputs.py`: automated checks for generated tables, forecasts, recommendations and charts
- `outputs/charts/`: generated PNG charts
- `outputs/tables/`: generated CSV summaries, test predictions, metrics, forecast and recommendations
- `outputs/cleaned_sales_with_features.csv`: cleaned dataset
- `app.py`: Streamlit dashboard

## Run locally (macOS / VS Code)
Python 3.11 or newer is recommended. Use the same Python interpreter for installing dependencies and running the scripts. Open this folder (the folder containing `app.py`) in VS Code, then run these commands in its integrated terminal, one at a time:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python src/clean_data.py
python src/analyze_data.py
python src/forecast_and_restock.py
python src/validate_outputs.py
python3 -m streamlit run app.py
```

The forecasting step can take around 30 seconds on the test environment. Keep the terminal open while Streamlit runs; it prints a local URL to open in your browser. Re-running the three scripts regenerates the data outputs and charts.

## Upload to GitHub
1. Create a new repository on GitHub.
2. Upload the **contents of this project folder**, not the ZIP file and not an extra enclosing folder. At the repository's top level you should see `app.py`, `requirements.txt`, `README.md`, `data/`, `src/`, and `outputs/`. The academic report is maintained separately for university submission and is not included in this repository.
3. Do not upload `.venv/`, personal credentials, or secrets.

## Deploy with Streamlit Community Cloud
1. Sign in to Streamlit Community Cloud using GitHub.
2. Choose **Create app**, then select your repository and branch.
3. Set the main file path to `app.py` and deploy.
4. If deployment fails, inspect the app logs; the app needs the packages listed in `requirements.txt` and the repository paths above.

## Reproducibility
The Random Forest uses `random_state=42`. The pipeline recreates the cleaned data, summary tables, model metrics, holdout predictions, forecast outputs, charts and `outputs/project_run_summary.json`. The Random Forest is limited to one worker process for predictable resource use. Model metrics in the report are from the supplied synthetic dataset and must be interpreted only in that context.

## Dashboard verification
The dashboard was launched locally; the restock calculator and CSV download controls were confirmed working. Cloud deployment has not been claimed as verified.
