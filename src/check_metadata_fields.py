from pathlib import Path
import pyarrow.parquet as pq
import json

folder = Path("data/raw/raw_meta_Cell_Phones_and_Accessories")

fields = [
    "Brand",
    "Model Name",
    "Operating System",
    "OS",
    "Cellular Technology",
    "Form Factor",
    "RAM",
    "Memory Storage Capacity"
]

counts = {field: 0 for field in fields}
total = 0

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

            total += 1

            details = row["details"]

            if isinstance(details, str):
                try:
                    details = json.loads(details)
                except:
                    details = {}

            if not isinstance(details, dict):
                details = {}

            for field in fields:
                if details.get(field):
                    counts[field] += 1

print("\nTOTAL CELL PHONE PRODUCTS:", total)
print("\nMETADATA FIELD COUNTS:")

for field, count in counts.items():
    print(field, ":", count)