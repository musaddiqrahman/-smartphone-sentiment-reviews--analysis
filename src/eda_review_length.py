
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

file = "data/processed/smartphone_reviews_final_candidate.csv"

df = pd.read_csv(file)

df["word_count"] = df["review_text"].astype(str).str.split().str.len()

print("REVIEW LENGTH ANALYSIS")
print("---------------------")

print("\nTotal Reviews:", len(df))
print("Average Words:", round(df["word_count"].mean(), 2))
print("Median Words:", df["word_count"].median())

# Chart display: 0 to 300 words
chart_data = df[df["word_count"] <= 300]

print("\nReviews above 300 words:", (df["word_count"] > 300).sum())
print("Reviews shown in chart:", len(chart_data))

output_dir = Path("reports/figures")
output_dir.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(10, 6))

plt.hist(
    chart_data["word_count"],
    bins=30,
    edgecolor="black"
)

plt.title("Distribution of Smartphone Review Word Counts")
plt.xlabel("Number of Words")
plt.ylabel("Number of Reviews")

plt.xlim(0, 300)
plt.xticks(range(0, 301, 25))
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    output_dir / "review_length_distribution.png",
    dpi=300
)

plt.show()

print("\nChart saved: reports/figures/review_length_distribution.png")
