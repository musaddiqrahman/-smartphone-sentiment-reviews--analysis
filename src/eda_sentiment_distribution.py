import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

file = "data/processed/smartphone_reviews_final_candidate.csv"

df = pd.read_csv(file)

# Sentiment counts
sentiment_counts = df["sentiment"].value_counts()

print("SENTIMENT DISTRIBUTION ANALYSIS")
print("--------------------------------")

print("\nSentiment Counts:")
print(sentiment_counts)

print("\nSentiment Percentages:")
print(
    (df["sentiment"].value_counts(normalize=True) * 100)
    .round(2)
)

# Create output folder
output_dir = Path("reports/figures")
output_dir.mkdir(parents=True, exist_ok=True)

# Bar chart
plt.figure(figsize=(9, 5))

sentiment_counts.reindex(
    ["Positive", "Neutral", "Negative"]
).plot(kind="bar")

plt.title("Smartphone Review Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    output_dir / "sentiment_distribution.png",
    dpi=300
)

plt.show()

print("\nChart saved: reports/figures/sentiment_distribution.png")
