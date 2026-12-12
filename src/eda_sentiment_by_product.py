
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import textwrap

review_file = "data/processed/smartphone_reviews_final_candidate.csv"
product_file = "data/interim/smartphone_asin_allowlist_expanded.csv"

# Load datasets
reviews = pd.read_csv(review_file)
products = pd.read_csv(product_file)

print("SENTIMENT DISTRIBUTION BY SMARTPHONE")
print("------------------------------------")

# Get actual smartphone names
products = products[["parent_asin", "title"]].rename(
    columns={"title": "product_title"}
)

df = reviews.merge(
    products,
    on="parent_asin",
    how="left"
)

# Identify Top 10 most-reviewed smartphones
top_10_asins = (
    df["parent_asin"]
    .value_counts()
    .head(10)
    .index
)

top_10 = df[df["parent_asin"].isin(top_10_asins)].copy()

# Count sentiments for each smartphone
sentiment_counts = pd.crosstab(
    top_10["product_title"],
    top_10["sentiment"]
)

sentiment_order = ["Negative", "Neutral", "Positive"]

sentiment_counts = sentiment_counts.reindex(
    columns=sentiment_order,
    fill_value=0
)

print("\nSENTIMENT COUNTS BY SMARTPHONE")
print("--------------------------------")
print(sentiment_counts)

# Calculate percentages
sentiment_percentages = (
    sentiment_counts.div(
        sentiment_counts.sum(axis=1),
        axis=0
    ) * 100
)

print("\nSENTIMENT PERCENTAGES BY SMARTPHONE")
print("-----------------------------------")
print(sentiment_percentages.round(2))

# Prepare readable chart labels
sentiment_percentages.index = [
    textwrap.fill(str(name), width=45)
    for name in sentiment_percentages.index
]

# Create output directory
output_dir = Path("reports/figures")
output_dir.mkdir(parents=True, exist_ok=True)

# Create 100% stacked bar chart
ax = sentiment_percentages.plot(
    kind="barh",
    stacked=True,
    figsize=(14, 11),
    width=0.85
)

# Add percentage labels inside colored bars
text_colors = ["white", "black", "white"]

for container, text_color in zip(ax.containers, text_colors):
    labels = [
        f"{value:.1f}%"
        for value in container.datavalues
    ]

    ax.bar_label(
        container,
        labels=labels,
        label_type="center",
        fontsize=9,
        fontweight="bold",
        color=text_color
    )

# Title
fig = ax.get_figure()

fig.suptitle(
    "Sentiment Distribution by Top 10 Smartphones",
    fontsize=16,
    fontweight="bold",
    y=0.98
)

# Axis labels
ax.set_xlabel(
    "Percentage of Reviews (%)",
    fontsize=11,
    labelpad=1
)

ax.set_ylabel(
    "Smartphone Product",
    fontsize=11
)

ax.set_xlim(0, 100)

# Smartphone name spacing
ax.tick_params(
    axis="y",
    labelsize=8,
    pad=10
)

for label in ax.get_yticklabels():
    label.set_linespacing(1.5)

# Legend and grid
ax.legend(
    title="Sentiment",
    loc="lower right"
)

ax.grid(
    axis="x",
    alpha=0.25
)

# Title spacing
plt.tight_layout(
    rect=[0, 0, 1, 0.94]
)

# Save chart
plt.savefig(
    output_dir / "sentiment_by_smartphone.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(
    "\nChart saved: reports/figures/sentiment_by_smartphone.png"
)
