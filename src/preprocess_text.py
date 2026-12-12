
import pandas as pd
import re
from pathlib import Path

print("TEXT PREPROCESSING STARTED")
print("-" * 40)

# File paths
input_path = Path("data/processed/smartphone_reviews_final_candidate.csv")
output_path = Path("data/processed/smartphone_reviews_preprocessed.csv")

# Load dataset
df = pd.read_csv(input_path)

print("Original dataset shape:", df.shape)

# Text cleaning function
def clean_text(text):

    # Convert text to string
    text = str(text)

    # Convert to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Remove extra spaces and newlines
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing spaces
    text = text.strip()

    return text


# Preserve original review text
df["review_text_original"] = df["review_text"]

# Apply text cleaning
df["cleaned_text"] = df["review_text"].apply(clean_text)

# Check empty cleaned reviews
empty_reviews = (df["cleaned_text"].str.len() == 0).sum()

# Save preprocessed dataset
df.to_csv(output_path, index=False, encoding="utf-8-sig")

print("\nPREPROCESSING COMPLETED")
print("-" * 40)

print("Total reviews:", len(df))
print("Empty cleaned reviews:", empty_reviews)
print("Original text preserved:", "review_text_original" in df.columns)
print("Cleaned text column:", "cleaned_text" in df.columns)
print("Saved file:", output_path)

# Display examples
print("\nBEFORE AND AFTER CLEANING")
print("-" * 40)

for i in range(3):
    print("\nOriginal:")
    print(df["review_text_original"].iloc[i][:250])

    print("\nCleaned:")
    print(df["cleaned_text"].iloc[i][:250])

    print("-" * 40)
