import pandas as pd
import json
import csv
from pathlib import Path

BASE = Path("data")
ALLOWLIST = BASE / "interim" / "smartphone_asin_allowlist.csv"
INPUT = BASE / "raw" / "review_categories" / "Cell_Phones_and_Accessories.jsonl"
OUTPUT = BASE / "processed" / "smartphone_reviews_raw.csv"

BASE.joinpath("processed").mkdir(parents=True, exist_ok=True)

products = pd.read_csv(ALLOWLIST, dtype=str)
approved = set(products["parent_asin"].dropna().str.strip())

fields = [
    "asin", "parent_asin", "rating", "title",
    "text", "timestamp", "verified_purchase", "helpful_vote"
]

total = 0
matched = 0
skipped = 0

print("SMARTPHONE REVIEW EXTRACTION STARTED")
print("Approved parent ASINs:", len(approved))
print("Output:", OUTPUT)
print("Please wait. The input file is 9.34 GB.")

with INPUT.open("r", encoding="utf-8") as source, \
     OUTPUT.open("w", encoding="utf-8", newline="") as target:

    writer = csv.DictWriter(target, fieldnames=fields)
    writer.writeheader()

    for line in source:
        total += 1

        try:
            review = json.loads(line)
            parent = str(review.get("parent_asin") or "").strip()
            rating = float(review.get("rating", 0))
            text = str(review.get("text") or "").strip()

            if parent not in approved:
                continue

            if not text or rating not in [1, 2, 3, 4, 5]:
                skipped += 1
                continue

            writer.writerow({key: review.get(key) for key in fields})
            matched += 1

        except (json.JSONDecodeError, ValueError, TypeError):
            skipped += 1

        if total % 1_000_000 == 0:
            print(
                f"Scanned: {total:,} | "
                f"Matched: {matched:,} | "
                f"Skipped: {skipped:,}"
            )

print("\nEXTRACTION COMPLETED")
print("--------------------")
print("Total reviews scanned:", f"{total:,}")
print("Smartphone reviews extracted:", f"{matched:,}")
print("Skipped records:", f"{skipped:,}")
print("Output file:", OUTPUT)
print("Output size (MB):", round(OUTPUT.stat().st_size / (1024**2), 2))
