
import json
import pandas as pd
from pathlib import Path

review_file = Path(
    "data/raw/review_categories/Cell_Phones_and_Accessories.jsonl"
)

old_allowlist = pd.read_csv(
    "data/interim/smartphone_asin_allowlist.csv"
)

expanded_allowlist = pd.read_csv(
    "data/interim/smartphone_asin_allowlist_expanded.csv"
)

old_asins = set(old_allowlist["parent_asin"].astype(str).str.strip())
all_asins = set(expanded_allowlist["parent_asin"].astype(str).str.strip())

new_asins = all_asins - old_asins

columns = [
    "asin",
    "parent_asin",
    "rating",
    "title",
    "text",
    "timestamp",
    "verified_purchase",
    "helpful_vote"
]

new_reviews = []
total_scanned = 0
matched = 0
bad_json = 0

print("NEW SMARTPHONE REVIEW EXTRACTION STARTED")
print("New products:", len(new_asins))

with open(review_file, "r", encoding="utf-8") as f:
    for line in f:
        total_scanned += 1

        try:
            review = json.loads(line)

            parent_asin = str(
                review.get("parent_asin", "")
            ).strip()

            if parent_asin in new_asins:
                new_reviews.append({
                    "asin": review.get("asin"),
                    "parent_asin": parent_asin,
                    "rating": review.get("rating"),
                    "title": review.get("title"),
                    "text": review.get("text"),
                    "timestamp": review.get("timestamp"),
                    "verified_purchase": review.get("verified_purchase"),
                    "helpful_vote": review.get("helpful_vote")
                })

                matched += 1

        except json.JSONDecodeError:
            bad_json += 1

        if total_scanned % 2_000_000 == 0:
            print("Scanned:", f"{total_scanned:,}",
                  "| Extracted:", f"{matched:,}")

df = pd.DataFrame(new_reviews, columns=columns)

output_file = Path(
    "data/processed/new_smartphone_reviews_raw.csv"
)

df.to_csv(output_file, index=False)

print("\nEXTRACTION COMPLETE")
print("Total scanned:", f"{total_scanned:,}")
print("New products:", len(new_asins))
print("Extracted reviews:", f"{len(df):,}")
print("Invalid JSON lines:", bad_json)
print("Unique parent ASINs found:", df["parent_asin"].nunique())
print("Saved:", output_file)

