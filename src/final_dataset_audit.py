import pandas as pd

file = "data/processed/smartphone_reviews_combined_candidate.csv"

df = pd.read_csv(file)

print("FINAL DATASET QUALITY AUDIT")
print("---------------------------")

print("Total reviews:", len(df))
print("Unique products:", df["parent_asin"].nunique())

print("\nMissing values:")
print(df.isna().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nRating distribution:")
print(df["rating"].value_counts().sort_index())

print("\nSentiment distribution:")
print(df["sentiment"].value_counts())

print("\nSentiment percentages:")
print(
    (df["sentiment"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nReview text length:")
print(df["review_text"].astype(str).str.len().describe())

print("\nDate range:")
print(pd.to_datetime(df["timestamp"], unit="ms", errors="coerce").min())
print(pd.to_datetime(df["timestamp"], unit="ms", errors="coerce").max())

print("\nFINAL AUDIT COMPLETED")