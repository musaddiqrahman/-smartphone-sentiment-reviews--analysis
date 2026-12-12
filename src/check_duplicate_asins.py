
import pandas as pd
from pathlib import Path

folder = Path("data/interim")

# Reviewed CSV files only
files = list(folder.glob("reviewed_smartphone_products_*.csv"))

if not files:
    print("No reviewed CSV files found.")
    raise SystemExit

all_data = []

for file in files:
    try:
        df = pd.read_csv(file)

        if "parent_asin" not in df.columns:
            print(f"SKIPPED (no parent_asin): {file.name}")
            continue

        df["source_file"] = file.name
        df["parent_asin"] = df["parent_asin"].astype(str).str.strip()
        all_data.append(df)

        print(f"READ: {file.name} | Records: {len(df)}")

    except Exception as e:
        print(f"ERROR: {file.name} | {e}")

if not all_data:
    print("No valid reviewed CSV data found.")
    raise SystemExit

combined = pd.concat(all_data, ignore_index=True)

# Find ASINs appearing more than once
duplicates = combined[
    combined.duplicated(subset=["parent_asin"], keep=False)
].sort_values("parent_asin")

# Save duplicate report
output = folder / "duplicate_asin_report.csv"
duplicates.to_csv(output, index=False, encoding="utf-8-sig")

print("\n========== DUPLICATE REPORT ==========")
print("Reviewed files:", len(all_data))
print("Total records:", len(combined))
print("Unique ASINs:", combined["parent_asin"].nunique())
print("Duplicate ASIN records:", len(duplicates))
print("Duplicate ASIN groups:", duplicates["parent_asin"].nunique())
print("Report saved:", output)
print("\nNo original files were deleted or modified.")
