from pathlib import Path
import pyarrow.parquet as pq

folder = Path("data/raw/raw_meta_Cell_Phones_and_Accessories")

target_asins = {
    "B07SG731NV",
    "B098BK2SJ5",
    "B0BXKWGCSW",
    "B07Y3LNH5Q",
    "B000F1YONS",
    "B000SZTTV8",
    "B08LTDHSW9",
    "B0BF9NZWJ4",
    "B00CLGBCK8",
    "B0C24XTSDQ"
}

for file in sorted(folder.glob("*.parquet")):
    parquet_file = pq.ParquetFile(file)

    for batch in parquet_file.iter_batches(
        batch_size=5000,
        columns=["title", "parent_asin", "details"]
    ):
        for row in batch.to_pylist():
            if row["parent_asin"] in target_asins:
                print("\nASIN:", row["parent_asin"])
                print("TITLE:", row["title"])
                print("DETAILS:", row["details"])
                target_asins.remove(row["parent_asin"])

    if not target_asins:
        break