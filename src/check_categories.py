from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq

counter = Counter()

folder = Path("data/raw/raw_meta_Cell_Phones_and_Accessories")
files = sorted(folder.glob("*.parquet"))

for file in files:
    print("Checking:", file.name)

    parquet_file = pq.ParquetFile(file)

    for batch in parquet_file.iter_batches(
        batch_size=5000,
        columns=["categories"]
    ):
        categories = batch.column(0).to_pylist()

        for category in categories:
            if category:
                category_name = " > ".join(category)
                counter[category_name] += 1

print("\nTOP PRODUCT CATEGORIES:")

for count, category in counter.most_common(40):
    print(count, "|", category)

print("\nCompleted!")