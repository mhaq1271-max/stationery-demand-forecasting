import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime

from openpyxl import load_workbook

SOURCE = Path("data/raw/uci/online_retail_ii.xlsx")
OUTPUT = Path("data/processed/uci_uk_daily_product_demand.csv")
AUDIT = Path("outputs/tables/uci_external_validation_cleaning_audit.json")

EXCLUDED_CODES = {
    "ADJUST", "ADJUST2", "AMAZONFEE", "BANK CHARGES",
    "C2", "D", "DOT", "M", "POST", "S"
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
AUDIT.parent.mkdir(parents=True, exist_ok=True)

daily = defaultdict(lambda: {
    "quantity": 0,
    "revenue": 0.0,
    "transaction_rows": 0,
    "descriptions": set()
})

counts = Counter()
original_codes_by_normalized = defaultdict(set)
total_uk_revenue = 0.0
total_uk_units = 0
wb = load_workbook(SOURCE, read_only=True, data_only=True)

for ws in wb.worksheets:
    headers = next(ws.iter_rows(min_row=1, max_row=1, values_only=True))
    idx = {name: headers.index(name) for name in headers}

    for row in ws.iter_rows(min_row=2, values_only=True):
        counts["All source rows"] += 1

        country = row[idx["Country"]]
        if str(country).strip() != "United Kingdom":
            counts["Non-UK rows excluded"] += 1
            continue

        counts["UK source rows"] += 1

        invoice = row[idx["Invoice"]]
        stock = row[idx["StockCode"]]
        description = row[idx["Description"]]
        quantity = row[idx["Quantity"]]
        date = row[idx["InvoiceDate"]]
        price = row[idx["Price"]]

        if str(invoice).strip().upper().startswith("C"):
            counts["Cancellation rows excluded"] += 1
            continue

        if stock is None or not str(stock).strip():
            counts["Missing stock code excluded"] += 1
            continue

        if date is None or not isinstance(date, datetime):
            counts["Invalid transaction date excluded"] += 1
            continue

        if not isinstance(quantity, (int, float)):
            counts["Invalid quantity excluded"] += 1
            continue

        if quantity <= 0:
            counts["Non-positive quantity excluded"] += 1
            continue

        if not isinstance(price, (int, float)):
            counts["Invalid price excluded"] += 1
            continue

        if price <= 0:
            counts["Non-positive price excluded"] += 1
            continue

        original_code = str(stock).strip()
        code = original_code.upper()
        if code in EXCLUDED_CODES or code.startswith("GIFT_"):
            counts["Non-merchandise rows excluded"] += 1
            continue

        original_codes_by_normalized[code].add(original_code)

        revenue = quantity * price
        day = date.date().isoformat()
        key = (day, code)

        item = daily[key]
        item["quantity"] += quantity
        item["revenue"] += revenue
        item["transaction_rows"] += 1

        if description is not None and str(description).strip():
            item["descriptions"].add(str(description).strip())

        counts["Retained merchandise transaction rows"] += 1
        total_uk_units += quantity
        total_uk_revenue += revenue

wb.close()

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Date", "StockCode", "Description",
        "Quantity_Sold", "Revenue_GBP", "Transaction_Rows"
    ])

    for (day, code), item in sorted(daily.items()):
        descriptions = sorted(item["descriptions"])
        writer.writerow([
            day,
            code,
            " | ".join(descriptions) if descriptions else "[MISSING]",
            item["quantity"],
            round(item["revenue"], 3),
            item["transaction_rows"]
        ])

normalized_variants = {
    key: sorted(values)
    for key, values in original_codes_by_normalized.items()
    if len(values) > 1
}

dates = [key[0] for key in daily]
products = {key[1] for key in daily}

audit = {
    "source": str(SOURCE),
    "output": str(OUTPUT),
    "country_scope": "United Kingdom",
    "cleaning_rules": [
        "Exclude cancellation invoices",
        "Exclude missing stock codes and invalid dates",
        "Exclude invalid or non-positive quantities",
        "Exclude invalid or non-positive prices",
        "Exclude identified non-merchandise stock codes and gift vouchers",
        "Retain missing customer IDs and missing descriptions when stock code is valid"
    ],
    "row_counts": dict(counts),
    "case_variant_groups_consolidated": normalized_variants,
    "case_variant_group_count": len(normalized_variants),
    "retained_daily_product_records": len(daily),
    "distinct_products": len(products),
    "distinct_transaction_dates": len(set(dates)),
    "first_transaction_date": min(dates) if dates else None,
    "last_transaction_date": max(dates) if dates else None,
    "retained_quantity_units": total_uk_units,
    "retained_merchandise_revenue_gbp": round(total_uk_revenue, 2),
    "daily_product_dataset": str(OUTPUT)
}

with AUDIT.open("w", encoding="utf-8") as f:
    json.dump(audit, f, indent=2)

print("EXTERNAL DATA PREPARATION COMPLETED")
print("Daily dataset:", OUTPUT)
print("Cleaning audit:", AUDIT)
print("Retained transaction rows:", counts["Retained merchandise transaction rows"])
print("Daily product records:", len(daily))
print("Distinct products:", len(products))
print("Distinct dates:", len(set(dates)))
print("Date range:", min(dates), "to", max(dates))
print("Retained units:", total_uk_units)
print("Retained revenue (GBP):", round(total_uk_revenue, 2))
print("Non-merchandise rows excluded:", counts["Non-merchandise rows excluded"])
print("Case-variant groups consolidated:", len(normalized_variants))
