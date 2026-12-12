
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

file = "data/processed/smartphone_reviews_final_candidate.csv"

df = pd.read_csv(file)

# Calculate review word count
df["word_count"] = df["review_text"].astype(str).str.split().str.len()

print("SENTIMENT VS REVIEW LENGTH ANALYSIS")
print("-----------------------------------")

# Average review length by sentiment
result = df.groupby("sentiment")["word_count"].agg(
    ["count", "mean", "median"]
).round(2)

print("\nReview Length Statistics by Sentiment:")
print(result)

# Chart
output_dir = Path("reports/figures")
output_dir.mkdir(parents=True, exist_ok=True)

sentiment_order = ["Negative", "Neutral", "Positive"]

average_words = (
    df.groupby("sentiment")["word_count"]
    .mean()
    .reindex(sentiment_order)
)

plt.figure(figsize=(9, 6))

bars = plt.bar(
    average_words.index,
    average_words.values,
    edgecolor="black"
)

plt.title("Average Review Length by Sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Average Number of Words")

plt.bar_label(bars, fmt="%.1f", padding=4)

plt.tight_layout()

plt.savefig(
    output_dir / "sentiment_review_length.png",
    dpi=300
)

plt.show()

print("\nChart saved: reports/figures/sentiment_review_length.png")
