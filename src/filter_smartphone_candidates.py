from pathlib import Path
import pyarrow.parquet as pq
import csv

folder = Path("data/raw/raw_meta_Cell_Phones_and_Accessories")
output = Path("data/interim/smartphone_product_candidates.csv")

excluded_words = [
    "flip phone",
    "flip phones",
    "feature phone",
    "senior phone",
    "senior cell phone",
    "keypad",
    "ipod",
    "motorizr",
    "blu tank",
    "blu zoey",
    "cymbal"
]

candidates = {}
total_checked = 0

for file in sorted(folder.glob("*.parquet")):
    print("Checking:", file.name)

    parquet_file = pq.ParquetFile(file)

    for batch in parquet_file.iter_batches(
        batch_size=5000,
        columns=["title", "categories", "parent_asin"]
    ):
        for row in batch.to_pylist():
            categories = row["categories"] or []
            title = row["title"] or ""
            asin = row["parent_asin"]

            if "Cell Phones" not in categories:
                continue

            total_checked += 1
            title_lower = title.lower()

            if any(word in title_lower for word in excluded_words):
                continue

            if asin:
                candidates[asin] = title

output.parent.mkdir(parents=True, exist_ok=True)

with open(output, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["parent_asin", "title"])

    for asin, title in candidates.items():
        writer.writerow([asin, title])

print("\nTOTAL CELL PHONE PRODUCTS:", total_checked)
print("CANDIDATE PRODUCTS:", len(candidates))
print("SAVED FILE:", output)

print("\nLAST 100 CANDIDATES:")

for asin, title in list(candidates.items())[-100:]:
    print(asin, "|", title)
