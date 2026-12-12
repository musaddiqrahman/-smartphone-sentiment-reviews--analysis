import pandas as pd
from pathlib import Path

old_file = Path("data/processed/smartphone_reviews_clean.csv")
new_file = Path("data/processed/new_smartphone_reviews_clean.csv")

old_df = pd.read_csv(old_file)
new_df = pd.read_csv(new_file)

print("DATASET COMBINATION STARTED")
print("---------------------------")

print("Original clean reviews:", len(old_df))
print("New clean reviews:", len(new_df))

# Combine datasets
combined = pd.concat(
    [old_df, new_df],
    ignore_index=True,
    sort=False
)

print("\nCombined rows before final duplicate check:", len(combined))

# Check exact duplicates
duplicate_count = combined.duplicated().sum()
print("Exact duplicate rows:", duplicate_count)

# Remove exact duplicates
combined = combined.drop_duplicates().copy()

# Save as a separate final candidate file
output_file = Path(
    "data/processed/smartphone_reviews_combined_candidate.csv"
)

combined.to_csv(output_file, index=False)

print("\nCOMBINATION COMPLETE")
print("Final rows:", len(combined))
print("Unique products:", combined["parent_asin"].nunique())

print("\nSentiment distribution:")
print(combined["sentiment"].value_counts())

print("\nSaved:", output_file)