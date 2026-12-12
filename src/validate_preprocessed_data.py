
import pandas as pd

print("PREPROCESSED DATA VALIDATION")
print("-" * 40)

# Load original and preprocessed datasets
original = pd.read_csv(
    "data/processed/smartphone_reviews_final_candidate.csv"
)

processed = pd.read_csv(
    "data/processed/smartphone_reviews_preprocessed.csv"
)

# Dataset shapes
print("Original shape:", original.shape)
print("Processed shape:", processed.shape)

# Check row count
print("\nRow count unchanged:",
      len(original) == len(processed))

# Check sentiment labels
print("Sentiment labels unchanged:",
      original["sentiment"].equals(processed["sentiment"]))

# Check original review text
print("Original review text preserved:",
      original["review_text"].equals(
          processed["review_text_original"]
      ))

# Check cleaned text
print("Cleaned text available:",
      processed["cleaned_text"].notna().all())

# Check duplicate reviews
print("\nDuplicate cleaned reviews:",
      processed["cleaned_text"].duplicated().sum())

# Sentiment distribution
print("\nSentiment distribution:")
print(processed["sentiment"].value_counts())

print("\nVALIDATION COMPLETED")
