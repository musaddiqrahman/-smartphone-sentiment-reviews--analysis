from pathlib import Path
import pyarrow.parquet as pq
from collections import Counter
import json

folder = Path("data/raw/raw_meta_Cell_Phones_and_Accessories")

brands = Counter()

for file in sorted(folder.glob("*.parquet")):
    print("Checking:", file.name)

    parquet_file = pq.ParquetFile(file)

    for batch in parquet_file.iter_batches(
        batch_size=5000,
        columns=["categories", "details"]
    ):
        for row in batch.to_pylist():

            if "Cell Phones" not in (row["categories"] or []):
                continue

            details = row["details"]

            if isinstance(details, str):
                try:
                    details = json.loads(details)
                except:
                    details = {}

            if isinstance(details, dict):
                brand = details.get("Brand")

                if brand:
                    brands[str(brand).strip()] += 1

print("\nTOP 60 BRANDS:\n")

for brand, count in brands.most_common(60):
    print(brand, ":", count)