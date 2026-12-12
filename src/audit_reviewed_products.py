
import pandas as pd
from pathlib import Path

folder = Path("data/interim")

files = sorted(folder.glob("reviewed_smartphone_products_*.csv"))

all_data = []

print("FILES FOUND:", len(files))

for file in files:
    df = pd.read_csv(file)
    print(f"{file.name}: {len(df)} records")
    df["source_file"] = file.name
    all_data.append(df)

combined = pd.concat(all_data, ignore_index=True)

print("\n========== COMBINED AUDIT ==========")
print("Total records:", len(combined))
print("Unique ASINs:", combined["parent_asin"].nunique())
print("Duplicate ASIN records:",
      combined["parent_asin"].duplicated().sum())

print("\nCLASSIFICATION TOTALS:")
print(combined["review_status"].value_counts(dropna=False))

duplicates = combined[
    combined["parent_asin"].duplicated(keep=False)
]

manual = combined[
    combined["review_status"] == "NEEDS_MANUAL_CHECK"
]

print("\nDUPLICATE RECORDS:")
print(duplicates[["parent_asin", "title", "source_file"]].to_string(index=False))

print("\nMANUAL CHECK PRODUCTS:", len(manual))
print(manual[["parent_asin", "title"]].to_string(index=False))

print("\n========== AUDIT FINISHED ==========")
