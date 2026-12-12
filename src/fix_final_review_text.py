import pandas as pd
from pathlib import Path

input_file = Path(
    "data/processed/smartphone_reviews_combined_candidate.csv"
)

output_file = Path(
    "data/processed/smartphone_reviews_final_candidate.csv"
)

df = pd.read_csv(input_file)

print("FINAL REVIEW TEXT FIX STARTED")
print("------------------------------")

print("Total rows:", len(df))

# Handle missing title and text
df["title"] = df["title"].fillna("").astype(str)
df["text"] = df["text"].fillna("").astype(str)

# Create review text for EVERY review
df["review_text"] = (
    df["title"].str.strip()
    + " "
    + df["text"].str.strip()
).str.strip()

# Check empty reviews
empty_reviews = (df["review_text"].str.len() == 0).sum()

print("Empty review texts:", empty_reviews)

# Save as a new candidate file
df.to_csv(output_file, index=False)

print("\nFINAL TEXT FIX COMPLETED")
print("Total reviews:", len(df))
print("Missing review_text:", df["review_text"].isna().sum())
print("Review text length:")
print(df["review_text"].str.len().describe())

print("\nSaved:", output_file)