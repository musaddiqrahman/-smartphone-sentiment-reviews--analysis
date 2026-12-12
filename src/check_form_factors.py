from pathlib import Path
import pyarrow.parquet as pq
from collections import Counter
import json

folder = Path("data/raw/raw_meta_Cell_Phones_and_Accessories")

form_factors = Counter()

for file in sorted(folder.glob("*.parquet")):
    print("Checking:", file.name)

    parquet_file = pq.ParquetFile(file)

    for batch in parquet_file.iter_batches(
        batch_size=5000,
        columns=["categories", "details"]
    ):
        for row in batch.to_pylist():

            categories = row["categories"] or []

            if "Cell Phones" not in categories:
                continue

            details = row["details"]

            if isinstance(details, str):
                try:
                    details = json.loads(details)
                except:
                    details = {}

            if isinstance(details, dict):
                value = details.get("Form Factor")

                if value:
                    form_factors[str(value).strip()] += 1

print("\nFORM FACTOR VALUES:\n")

for name, count in form_factors.most_common():
    print(name, ":", count)