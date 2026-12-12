from pathlib import Path
import pyarrow.parquet as pq
from collections import Counter
import json

folder = Path("data/raw/raw_meta_Cell_Phones_and_Accessories")

os_values = Counter()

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

            if not isinstance(details, dict):
                continue

            for field in ["Operating System", "OS"]:
                value = details.get(field)

                if value:
                    os_values[str(value).strip()] += 1

print("\nOPERATING SYSTEM VALUES:\n")

for name, count in os_values.most_common(50):
    print(name, ":", count)