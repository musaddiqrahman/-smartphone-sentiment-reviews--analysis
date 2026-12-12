import pandas as pd

file = "data/processed/smartphone_reviews_final_candidate.csv"
df = pd.read_csv(file)

print("FINAL DATASET VERIFICATION")
print("--------------------------")

print("Rows:", len(df))
print("Products:", df["parent_asin"].nunique())
print("Missing review text:", df["review_text"].isna().sum())
print("Empty review text:", (df["review_text"].str.strip() == "").sum())
print("Duplicate rows:", df.duplicated().sum())

print("\nRating values:")
print(sorted(df["rating"].unique()))

print("\nSentiment labels:")
print(sorted(df["sentiment"].unique()))

print("\nProduct review count:")
print(df.groupby("parent_asin").size().describe())

print("\nVerification completed.")