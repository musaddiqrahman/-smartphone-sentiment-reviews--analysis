import pandas as pd
from pathlib import Path

input_file = Path("data/processed/new_smartphone_reviews_raw.csv")

output_file = Path("data/processed/new_smartphone_reviews_clean.csv")

df = pd.read_csv(input_file)

print("NEW REVIEW CLEANING STARTED")
print("---------------------------")

print("Original rows:", len(df))

# Remove exact duplicate rows
df = df.drop_duplicates()

print("After duplicate removal:", len(df))

# Fill missing title and review text
df["title"] = df["title"].fillna("")
df["text"] = df["text"].fillna("")

# Create combined review text
df["review_text"] = (
    df["title"].astype(str).str.strip()
    + " "
    + df["text"].astype(str).str.strip()
).str.strip()

# Remove empty reviews
df = df[df["review_text"].str.len() > 0].copy()

# Create sentiment labels from ratings
def get_sentiment(rating):
    if rating <= 2:
        return "Negative"
    elif rating == 3:
        return "Neutral"
    else:
        return "Positive"

df["sentiment"] = df["rating"].apply(get_sentiment)

# Save cleaned data
df.to_csv(output_file, index=False)

print("\nCLEANING COMPLETE")
print("Final rows:", len(df))
print("Unique products:", df["parent_asin"].nunique())

print("\nSentiment distribution:")
print(df["sentiment"].value_counts())

print("\nSaved:", output_file)