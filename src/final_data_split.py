
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"

# Load complete preprocessed dataset
input_file = DATA_DIR / "smartphone_reviews_preprocessed.csv"

df = pd.read_csv(input_file)

print("\nFINAL DATA SPLITTING")
print("-" * 55)
print("Total reviews:", len(df))

# Required columns
required_columns = ["cleaned_text", "sentiment"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

# Remove rows with missing text or sentiment
df = df.dropna(subset=["cleaned_text", "sentiment"]).copy()

# Use cleaned text as group to prevent duplicate leakage
X = df["cleaned_text"]
y = df["sentiment"]
groups = df["cleaned_text"]

# First split: approximately 5/6 development, 1/6 final test
splitter_1 = StratifiedGroupKFold(
    n_splits=6,
    shuffle=True,
    random_state=42
)

development_indices, test_indices = next(
    splitter_1.split(X, y, groups)
)

development_df = df.iloc[development_indices].copy()
final_test_df = df.iloc[test_indices].copy()

# Second split: approximately 5/6 training, 1/6 validation
X_dev = development_df["cleaned_text"]
y_dev = development_df["sentiment"]
groups_dev = development_df["cleaned_text"]

splitter_2 = StratifiedGroupKFold(
    n_splits=6,
    shuffle=True,
    random_state=42
)

train_indices, validation_indices = next(
    splitter_2.split(X_dev, y_dev, groups_dev)
)

train_df = development_df.iloc[train_indices].copy()
validation_df = development_df.iloc[validation_indices].copy()

# Save new files without overwriting old splits
train_path = DATA_DIR / "train_data_v2.csv"
validation_path = DATA_DIR / "validation_data.csv"
test_path = DATA_DIR / "final_test_data.csv"

train_df.to_csv(train_path, index=False)
validation_df.to_csv(validation_path, index=False)
final_test_df.to_csv(test_path, index=False)

# Check duplicate text leakage
train_groups = set(train_df["cleaned_text"])
validation_groups = set(validation_df["cleaned_text"])
test_groups = set(final_test_df["cleaned_text"])

train_validation_overlap = train_groups & validation_groups
train_test_overlap = train_groups & test_groups
validation_test_overlap = validation_groups & test_groups

print("\nDATASET SIZES")
print("-" * 55)

for name, part in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Final Test", final_test_df)
]:
    print(
        f"{name}: {len(part)} reviews "
        f"({len(part) / len(df) * 100:.2f}%)"
    )

print("\nSENTIMENT DISTRIBUTION")
print("-" * 55)

for name, part in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Final Test", final_test_df)
]:
    print(f"\n{name}:")
    print(part["sentiment"].value_counts())
    print("\nPercentages:")
    print(
        (part["sentiment"].value_counts(normalize=True) * 100)
        .round(2)
    )

print("\nDUPLICATE TEXT LEAKAGE CHECK")
print("-" * 55)
print("Train-Validation overlap:", len(train_validation_overlap))
print("Train-Test overlap:", len(train_test_overlap))
print("Validation-Test overlap:", len(validation_test_overlap))

if (
    len(train_validation_overlap) == 0
    and len(train_test_overlap) == 0
    and len(validation_test_overlap) == 0
):
    print("\nSUCCESS: No duplicate text leakage detected!")
else:
    print("\nWARNING: Duplicate text leakage detected!")

print("\nFILES SAVED")
print(train_path)
print(validation_path)
print(test_path)

print("\nFINAL DATA SPLITTING COMPLETED")
