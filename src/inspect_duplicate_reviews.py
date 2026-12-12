
import pandas as pd

print("DUPLICATE SENTIMENT CONFLICT ANALYSIS")
print("-" * 45)

df = pd.read_csv(
    "data/processed/smartphone_reviews_preprocessed.csv"
)

# Group reviews by cleaned text
grouped = df.groupby("cleaned_text").agg(
    review_count=("sentiment", "size"),
    sentiment_count=("sentiment", "nunique"),
    sentiments=("sentiment", lambda x: ", ".join(sorted(set(x))))
).reset_index()

# Repeated texts only
repeated = grouped[grouped["review_count"] > 1]

# Repeated texts with conflicting sentiments
conflicts = repeated[repeated["sentiment_count"] > 1]

print("Unique repeated texts:", len(repeated))
print("Repeated texts with same sentiment:",
      len(repeated) - len(conflicts))
print("Repeated texts with conflicting sentiments:",
      len(conflicts))

print("\nCONFLICTING REVIEW EXAMPLES")
print("-" * 45)

for _, row in conflicts.head(10).iterrows():
    print("\nReview:", row["cleaned_text"][:250])
    print("Number of reviews:", row["review_count"])
    print("Sentiments:", row["sentiments"])
    print("-" * 45)
