import pandas as pd

file = "data/processed/new_smartphone_reviews_raw.csv"

df = pd.read_csv(file)

print("NEW REVIEW DATA CHECK")
print("---------------------")

print("Total rows:", len(df))
print("Unique products:", df["parent_asin"].nunique())

print("\nMissing values:")
print(df[["rating", "title", "text"]].isna().sum())

print("\nRating distribution:")
print(df["rating"].value_counts().sort_index())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nReview text examples:")
print(df[["rating", "title", "text"]].head(5).to_string())

print("\nColumns:")
print(df.columns.tolist())