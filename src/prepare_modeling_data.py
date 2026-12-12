
import pandas as pd

print("MODEL DATA PREPARATION")
print("-" * 45)

df = pd.read_csv(
    "data/processed/smartphone_reviews_preprocessed.csv"
)

# Required columns
required_columns = [
    "cleaned_text",
    "sentiment",
    "rating",
    "parent_asin"
]

print("Required columns check:")

for col in required_columns:
    print(f"{col}: {col in df.columns}")

# Remove rows with missing required values
df = df.dropna(subset=required_columns).copy()

# Review length
df["text_length"] = df["cleaned_text"].str.split().str.len()

print("\nTotal usable reviews:", len(df))

print("\nSentiment distribution:")
print(df["sentiment"].value_counts())

print("\nSentiment percentages:")
print(
    (df["sentiment"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nReview length statistics:")
print(df["text_length"].describe())

print("\nMODEL DATA PREPARATION CHECK COMPLETED")

