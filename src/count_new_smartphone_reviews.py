
import json
import pandas as pd
from pathlib import Path

review_file = Path(
    "data/raw/review_categories/Cell_Phones_and_Accessories.jsonl"
)

old_allowlist = pd.read_csv(
    "data/interim/smartphone_asin_allowlist.csv"
)

new_allowlist = pd.read_csv(
    "data/interim/smartphone_asin_allowlist_expanded.csv"
)

old_asins = set(old_allowlist["parent_asin"].astype(str))
all_asins = set(new_allowlist["parent_asin"].astype(str))

new_asins = all_asins - old_asins

counts = {asin: 0 for asin in new_asins}

print("SCANNING REVIEW FILE...")
print("New smartphone products:", len(new_asins))

total_scanned = 0

with open(review_file, "r", encoding="utf-8") as f:
    for line in f:
        total_scanned += 1

        try:
            review = json.loads(line)
            asin = str(review.get("parent_asin", "")).strip()

            if asin in counts:
                counts[asin] += 1

        except json.JSONDecodeError:
            continue

        if total_scanned % 2_000_000 == 0:
            print("Scanned:", f"{total_scanned:,}")

result = pd.DataFrame([
    {"parent_asin": asin, "new_review_count": count}
    for asin, count in counts.items()
])

result = result.merge(
    new_allowlist[["parent_asin", "title"]],
    on="parent_asin",
    how="left"
)

result = result.sort_values(
    "new_review_count",
    ascending=False
)

output = Path("data/interim/new_smartphone_review_counts.csv")
result.to_csv(output, index=False)

print("\nREVIEW COUNT AUDIT COMPLETE")
print("Total scanned:", f"{total_scanned:,}")
print("New products:", len(new_asins))
print("Additional reviews:", f"{result['new_review_count'].sum():,}")
print("Products with reviews:", (result["new_review_count"] > 0).sum())
print("Saved:", output)
print("\nTOP 20 PRODUCTS:")
print(result.head(20).to_string(index=False))
