
import pandas as pd

print("CONFLICTING DUPLICATES DETAILED AUDIT")
print("-" * 50)

df = pd.read_csv(
    "data/processed/smartphone_reviews_preprocessed.csv"
)

conflicting_texts = [
    "a a",
    "bad bad",
    "excelente excelente",
    "good good",
    "good good phone",
    "ok ok"
]

for review in conflicting_texts:

    subset = df[df["cleaned_text"] == review]

    print(f"\nREVIEW TEXT: {review}")
    print("Total occurrences:", len(subset))

    print(
        subset[
            ["rating", "sentiment", "parent_asin",
             "verified_purchase"]
        ].to_string(index=False)
    )

    print("-" * 50)
