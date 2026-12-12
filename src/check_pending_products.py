
import pandas as pd
from pathlib import Path

possible_file = Path(
    "data/interim/pending_possible_smartphones.csv"
)

manual_file = Path(
    "data/interim/pending_manual_check.csv"
)

possible = pd.read_csv(possible_file)
manual = pd.read_csv(manual_file)

possible["pending_source"] = "POSSIBLE_SMARTPHONE"
manual["pending_source"] = "NEEDS_MANUAL_CHECK"

combined = pd.concat(
    [possible, manual],
    ignore_index=True
)

print("\nPENDING PRODUCTS VERIFICATION")
print("------------------------------")

print("Possible smartphones:", len(possible))
print("Manual check:", len(manual))
print("Combined records:", len(combined))

print("\nColumns:")
print(combined.columns.tolist())

print("\nDuplicate ASINs:")
print(combined["parent_asin"].duplicated().sum())

output = Path(
    "data/interim/all_pending_products_for_final_review.csv"
)

combined.to_csv(output, index=False)

print("\nSaved:", output)
print("TOTAL:", len(combined))
