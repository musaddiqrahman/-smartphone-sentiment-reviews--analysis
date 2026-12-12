
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

file_path = "data/processed/smartphone_reviews_final_candidate.csv"

# Load dataset
df = pd.read_csv(file_path)

print("VERIFIED PURCHASE VS SENTIMENT ANALYSIS")
print("---------------------------------------")

# Convert verified purchase values into readable labels
df["purchase_type"] = df["verified_purchase"].map({
    True: "Verified Purchase",
    False: "Non-Verified Purchase"
})

# Count sentiments by purchase type
sentiment_counts = pd.crosstab(
    df["purchase_type"],
    df["sentiment"]
)

sentiment_order = ["Negative", "Neutral", "Positive"]

sentiment_counts = sentiment_counts.reindex(
    columns=sentiment_order,
    fill_value=0
)

print("\nSENTIMENT COUNTS BY PURCHASE TYPE")
print("---------------------------------")
print(sentiment_counts)

# Calculate percentages within each purchase group
sentiment_percentages = (
    sentiment_counts.div(
        sentiment_counts.sum(axis=1),
        axis=0
    ) * 100
)

print("\nSENTIMENT PERCENTAGES BY PURCHASE TYPE")
print("--------------------------------------")
print(sentiment_percentages.round(2))

# Create output directory
output_dir = Path("reports/figures")
output_dir.mkdir(parents=True, exist_ok=True)

# Create chart
ax = sentiment_percentages.plot(
    kind="bar",
    figsize=(10, 7),
    width=0.65
)

# Add percentage labels above bars
for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.1f%%",
        padding=3,
        fontsize=9
    )

ax.set_title(
    "Sentiment Comparison: Verified vs Non-Verified Purchases",
    fontsize=14,
    fontweight="bold",
    pad=20
)

ax.set_xlabel("Purchase Type", fontsize=11)
ax.set_ylabel("Percentage of Reviews (%)", fontsize=11)

ax.set_ylim(0, 100)

ax.legend(title="Sentiment")
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()

# Save chart
plt.savefig(
    output_dir / "verified_purchase_sentiment.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nChart saved: reports/figures/verified_purchase_sentiment.png")

