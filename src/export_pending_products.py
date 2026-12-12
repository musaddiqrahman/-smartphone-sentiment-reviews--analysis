
import pandas as pd
from pathlib import Path

folder = Path("data/interim")
files = list(folder.glob("reviewed_smartphone_products_*.csv"))

data = pd.concat(
    [pd.read_csv(file) for file in files],
    ignore_index=True
)

possible = data[
    data["review_status"] == "POSSIBLE_SMARTPHONE"
].copy()

manual = data[
    data["review_status"] == "NEEDS_MANUAL_CHECK"
].copy()

possible.to_csv(
    folder / "pending_possible_smartphones.csv",
    index=False
)

manual.to_csv(
    folder / "pending_manual_check.csv",
    index=False
)

print("POSSIBLE SMARTPHONES:", len(possible))
print("MANUAL CHECK:", len(manual))

print("\nPOSSIBLE SMARTPHONE PRODUCTS:")
print(
    possible[["parent_asin", "title"]]
    .to_string(index=False)
)
