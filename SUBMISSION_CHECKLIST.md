# Project verification and final-submission checklist

## Checks completed in the project audit working copy
- [x] ZIP archive integrity checked successfully (CRC test passed).
- [x] Re-ran `src/clean_data.py` and confirmed 15,887 rows, zero missing values and zero duplicate rows.
- [x] Re-ran `src/analyze_data.py` and regenerated the summary tables and four chart images.
- [x] Re-ran `src/forecast_and_restock.py`; the model metrics reproduced and the 30-day forecast and 25 restock rows were regenerated.
- [x] Checked that the forecast contains 750 rows for 25 items across 30 dates, with no negative or missing forecasts.
- [x] Checked Python syntax for the dashboard and pipeline scripts.
- [x] Launched the dashboard locally; confirmed the restock calculator and CSV download controls work.
- [x] Compared the report structure with the supplied Amity format document; inserted four generated charts and four report tables.
- [x] Verified A4 page size and one-inch margins in both report sections. Corrected PDF pagination: 69 pages; contents, all 10 table entries and all four figure entries checked.

- [x] Five-fold recursive rolling-origin evaluation completed.
- [x] H1, H2 and H3 hypothesis tests completed and documented.
- [x] Missing-data sensitivity analysis completed.
- [x] External validation completed and reported separately.
- [x] Separate extended abstract prepared and formatted.

## Must be completed before submission
- [ ] Final personalized report PDF and signed certificates are still pending.
- [ ] Replace `[STUDENT NAME]`, `[ENROLLMENT NUMBER]`, `[GUIDE NAME]`, `[GUIDE DESIGNATION]`, `[YEAR]` and `[DATE]` with accurate details.
- [ ] Have the authorised guide review and sign the certificate as required by the current university instructions.
- [ ] Review and sign the student declaration only after confirming it is accurate.
- [ ] Perform one final pipeline run after all report and packaging changes.
- [x] Dashboard launched locally; restock calculator and CSV download controls confirmed working.
- [ ] Check the current Amity University Online BCA submission notice for any additional cover pages, certificate wording, similarity report, PPT, guide forms or file-format rules. The supplied format has a chapter-number discrepancy: its contents page says Chapter 6 for recommendations/limitations, while a later sample heading says Chapter 7; this report follows the contents page, but confirm with the guide.
- [ ] Check Amity's AI-assistance policy and disclose assistance if required. Do not sign the declaration unless it accurately represents your contribution and complies with the University's rules.
- [ ] Review the report and viva answers so the student can explain the synthetic dataset, rolling one-step-ahead evaluation, MAE/RMSE, Random Forest, recursive forecast, zero-fill assumption and restock formula.

## Important scope and academic note
The dataset is synthetic educational data, not real shop transaction evidence. The forecast covers 1–30 January 2026 because the supplied data ends on 31 December 2025; it is not a live forecast for the current date. Default restock recommendations assume zero current stock and a seven-day lead time. Forecasts and restock quantities are illustrative decision support, not guaranteed sales or automatic purchase orders.

GitHub upload and Streamlit Community Cloud deployment are optional unless the project guide or current university instructions explicitly require them. Do not claim a live dashboard or cloud deployment has been verified until it has actually been tested.
