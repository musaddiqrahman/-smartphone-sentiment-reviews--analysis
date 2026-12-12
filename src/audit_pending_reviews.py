import pandas as pd
import json
from pathlib import Path
from collections import Counter

folder = Path("data/interim")
review_file = Path("data/raw/review_categories/Cell_Phones_and_Accessories.jsonl")

files = list(folder.glob("reviewed_smartphone_products*.csv"))
frames = []

for file in files:
    df = pd.read_csv(file, dtype=str)
    frames.append(df)

all_products = pd.concat(frames, ignore_index=True)
all_products["review_status"] = (
    all_products["review_status"].fillna("").str.strip().str.upper()
)

pending = all_products[
    all_products["review_status"].isin(
        ["POSSIBLE_SMARTPHONE", "NEEDS_MANUAL_CHECK"]
    )
].copy()

pending = pending.drop_duplicates(subset=["parent_asin"])
pending_ids = set(pending["parent_asin"].dropna().str.strip())

print("PENDING PRODUCT AUDIT STARTED")
print("Pending unique products:", len(pending_ids))
print("Scanning original review file...")

counts = Counter()
total = 0

with review_file.open("r", encoding="utf-8") as f:
    for line in f:
        total += 1
        try:
            review = json.loads(line)
            parent = str(review.get("parent_asin") or "").strip()

            if parent in pending_ids:
                if review.get("text") and review.get("rating") in [1, 2, 3, 4, 5]:
                    counts[parent] += 1

        except (json.JSONDecodeError, TypeError):
            continue

        if total % 2_000_000 == 0:
            print(f"Scanned: {total:,}")

pending["review_count"] = pending["parent_asin"].map(counts).fillna(0).astype(int)

output = folder / "pending_smartphone_review_audit.csv"
pending.to_csv(output, index=False)

print("\nPENDING AUDIT COMPLETED")
print("-----------------------")
print("Pending products:", len(pending))
print("Products with reviews:", (pending["review_count"] > 0).sum())
print("Products without reviews:", (pending["review_count"] == 0).sum())
print("Additional potential reviews:", pending["review_count"].sum())

print("\nTop 30 pending products:")
print(
    pending.sort_values("review_count", ascending=False)
    [["parent_asin", "title", "review_status", "review_count"]]
    .head(30).to_string(index=False)
)

print("\nSaved:", output)
