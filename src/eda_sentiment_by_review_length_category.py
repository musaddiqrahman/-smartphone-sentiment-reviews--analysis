
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

try:
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_PATH = BASE_DIR / "data" / "processed" / "smartphone_reviews_final_candidate.csv"
    OUTPUT_PATH = BASE_DIR / "reports" / "figures" / "sentiment_by_review_length_category.png"

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    # Calculate word count
    df["word_count"] = df["review_text"].astype(str).str.split().str.len()

    # Categorize review lengths
    df["review_length_category"] = pd.cut(
        df["word_count"],
        bins=[0, 19, 100, float("inf")],
        labels=["Short", "Medium", "Long"]
    )

    # Sentiment counts
    counts = pd.crosstab(
        df["review_length_category"],
        df["sentiment"]
    )

    counts = counts[["Negative", "Neutral", "Positive"]]

    print("\nSENTIMENT COUNTS BY REVIEW LENGTH")
    print("---------------------------------")
    print(counts)

    # Percentages within each length category
    percentages = pd.crosstab(
        df["review_length_category"],
        df["sentiment"],
        normalize="index"
    ) * 100

    percentages = percentages[["Negative", "Neutral", "Positive"]]

    print("\nSENTIMENT PERCENTAGES BY REVIEW LENGTH")
    print("--------------------------------------")
    print(percentages.round(2))

    # Grouped bar chart
    ax = percentages.plot(
        kind="bar",
        figsize=(11, 7),
        width=0.75
    )

    # Percentage labels above bars
    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.1f%%",
            padding=3,
            fontsize=9
        )

    ax.set_title(
        "Sentiment Distribution by Review Length",
        fontsize=14,
        pad=18
    )
    ax.set_xlabel("Review Length Category")
    ax.set_ylabel("Percentage of Reviews (%)")
    ax.set_ylim(0, 100)
    ax.legend(title="Sentiment")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    plt.xticks(rotation=0)
    plt.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.show()

    print("\nChart saved:", OUTPUT_PATH)

except Exception as error:
    print("\nERROR OCCURRED:")
    print(type(error).__name__, ":", error)

