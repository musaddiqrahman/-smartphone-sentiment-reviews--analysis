
import pandas as pd
from pathlib import Path


input_file = Path("data/interim/possible_smartphones_181_to_end.csv")

csv_file = Path("data/interim/possible_smartphones_981_1167.csv")
txt_file = Path("data/interim/remaining_products_981_1167.txt")

df = pd.read_csv(input_file)

# Products 981 to 1167
batch = df.iloc[800:987].copy()

if len(batch) != 187:
    raise ValueError(f"Expected 187 products, found {len(batch)}")

batch.to_csv(csv_file, index=False, encoding="utf-8-sig")

batch[["parent_asin", "title"]].to_string(
    index=False
)

txt_file.write_text(
    batch[["parent_asin", "title"]].to_string(index=False),
    encoding="utf-8"
)

print("FINAL BATCH CREATED SUCCESSFULLY")
print("Total products:", len(batch))
print("CSV file:", csv_file)
print("TXT file:", txt_file)
