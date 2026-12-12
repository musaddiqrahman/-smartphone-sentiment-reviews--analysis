
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "smartphone_reviews_final_candidate.csv"
OUTPUT_PATH = BASE_DIR / "reports" / "figures" / "yearly_review_counts.png"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Convert timestamp into date
df["review_date"] = pd.to_datetime(df["timestamp"], unit="ms")

# Extract year
df["year"] = df["review_date"].dt.year

# Count reviews by year
yearly_counts = df["year"].value_counts().sort_index()

print("\nYEARLY REVIEW COUNTS")
print("--------------------")
print(yearly_counts)

# Create chart
fig, ax = plt.subplots(figsize=(12, 6))

bars = ax.bar(
    yearly_counts.index.astype(str),
    yearly_counts.values
)

# Add count labels
ax.bar_label(bars, padding=3, fontsize=8)

ax.set_title("Year-wise Smartphone Review Counts", fontsize=14, pad=15)
ax.set_xlabel("Year")
ax.set_ylabel("Number of Reviews")
ax.tick_params(axis="x", rotation=45)
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)

plt.tight_layout()

# Save chart
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
plt.show()

print("\nChart saved:", OUTPUT_PATH)

