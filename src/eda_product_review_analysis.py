
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import textwrap

review_file = "data/processed/smartphone_reviews_final_candidate.csv"
product_file = "data/interim/smartphone_asin_allowlist_expanded.csv"

reviews = pd.read_csv(review_file)
products = pd.read_csv(product_file)

print("SMARTPHONE PRODUCT REVIEW ANALYSIS")
print("----------------------------------")

products = products[["parent_asin", "title"]].rename(
    columns={"title": "product_title"}
)

df = reviews.merge(
    products,
    on="parent_asin",
    how="left"
)

product_reviews = (
    df.groupby(["parent_asin", "product_title"])
    .size()
    .reset_index(name="total_reviews")
    .sort_values("total_reviews", ascending=False)
)

print("\nTotal Smartphone Products:", len(product_reviews))
print("Total Reviews:", len(df))
print("Missing Product Names:", df["product_title"].isna().sum())

top_10 = product_reviews.head(10).copy()

print("\nTOP 10 MOST-REVIEWED SMARTPHONES")
print("--------------------------------")

for rank, (_, row) in enumerate(top_10.iterrows(), start=1):
    print(f"{rank}. {row['product_title']} | Reviews: {row['total_reviews']}")

# Keep complete names and wrap them into multiple lines
top_10["display_name"] = top_10["product_title"].fillna("Unknown").apply(
    lambda name: textwrap.fill(str(name), width=42)
)

# Reverse order for horizontal bar chart
plot_data = top_10.iloc[::-1]

fig, ax = plt.subplots(figsize=(15, 11))

bars = ax.barh(
    plot_data["display_name"],
    plot_data["total_reviews"],
    edgecolor="black"
)

ax.set_title("Top 10 Most-Reviewed Smartphones", fontsize=16, pad=15)
ax.set_xlabel("Number of Reviews", fontsize=12)
ax.set_ylabel("Smartphone Product", fontsize=12)

ax.bar_label(bars, fmt="%d", padding=5, fontsize=10)

ax.tick_params(axis="y", labelsize=9)
ax.tick_params(axis="x", labelsize=10)

ax.grid(axis="x", alpha=0.3)
ax.set_axisbelow(True)

ax.margins(x=0.12)
plt.subplots_adjust(left=0.42, right=0.96, top=0.92, bottom=0.08)

output_dir = Path("reports/figures")
output_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output_dir / "top_10_smartphone_reviews.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nChart saved: reports/figures/top_10_smartphone_reviews.png")
