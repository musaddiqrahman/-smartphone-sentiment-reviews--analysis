import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

file = "data/processed/smartphone_reviews_final_candidate.csv"

df = pd.read_csv(file)

print("RATING ANALYSIS")
print("----------------")

rating_counts = df["rating"].value_counts().sort_index()

print("\nRating Counts:")
print(rating_counts)

print("\nRating Percentages:")
print(
    (df["rating"].value_counts(normalize=True).sort_index() * 100)
    .round(2)
)

print("\nAverage Rating:")
print(round(df["rating"].mean(), 2))

print("\nMedian Rating:")
print(df["rating"].median())

# Output folder
output_dir = Path("reports/figures")
output_dir.mkdir(parents=True, exist_ok=True)

# Chart
plt.figure(figsize=(9, 5))

rating_counts.plot(kind="bar")

plt.title("Smartphone Reviews - Star Rating Distribution")
plt.xlabel("Star Rating")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    output_dir / "rating_distribution.png",
    dpi=300
)

plt.show()

print("\nChart saved: reports/figures/rating_distribution.png")