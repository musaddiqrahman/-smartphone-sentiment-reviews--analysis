
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

print("TRAIN-TEST SPLIT STARTED")
print("-" * 45)

# Load prepared dataset
df = pd.read_csv(
    "data/processed/smartphone_reviews_preprocessed.csv"
)

# Required columns validation
df = df.dropna(
    subset=["cleaned_text", "sentiment"]
).copy()

# Features, target and groups
X = df["cleaned_text"]
y = df["sentiment"]
groups = df["cleaned_text"]

# 80/20 split with duplicate-text protection
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_index, test_index = next(
    splitter.split(X, y, groups)
)

# Create train and test datasets
train_df = df.iloc[train_index].copy()
test_df = df.iloc[test_index].copy()

# Check text overlap
train_texts = set(train_df["cleaned_text"])
test_texts = set(test_df["cleaned_text"])

overlap = train_texts.intersection(test_texts)

# Save datasets
train_df.to_csv(
    "data/processed/train_data.csv",
    index=False,
    encoding="utf-8-sig"
)

test_df.to_csv(
    "data/processed/test_data.csv",
    index=False,
    encoding="utf-8-sig"
)

# Display results
print("\nTRAINING DATA")
print("Total reviews:", len(train_df))
print(train_df["sentiment"].value_counts())

print("\nTESTING DATA")
print("Total reviews:", len(test_df))
print(test_df["sentiment"].value_counts())

print("\nSPLIT VALIDATION")
print("Total reviews:", len(train_df) + len(test_df))
print("Training percentage:",
      round(len(train_df) / len(df) * 100, 2), "%")
print("Testing percentage:",
      round(len(test_df) / len(df) * 100, 2), "%")

print("Duplicate text overlap:", len(overlap))

print("\nFiles saved:")
print("data/processed/train_data.csv")
print("data/processed/test_data.csv")

print("\nTRAIN-TEST SPLIT COMPLETED")
