from pathlib import Path
import pyarrow.parquet as pq

folder = Path("data/raw/raw_meta_Cell_Phones_and_Accessories")

total = 0
shown = 0

for file in sorted(folder.glob("*.parquet")):
    parquet_file = pq.ParquetFile(file)

    for batch in parquet_file.iter_batches(
        batch_size=5000,
        columns=["title", "categories", "parent_asin"]
    ):
        rows = batch.to_pylist()

        for row in rows:
            categories = row["categories"] or []

            if "Cell Phones" in categories:
                total += 1

                if shown < 30:
                    print("\nTITLE:", row["title"])
                    print("ASIN:", row["parent_asin"])
                    print("CATEGORY:", categories)
                    shown += 1

print("\nTOTAL CELL PHONE PRODUCTS:", total)