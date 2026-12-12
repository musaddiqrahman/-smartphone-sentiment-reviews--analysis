
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

try:
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_PATH = BASE_DIR / "data" / "processed" / "smartphone_reviews_final_candidate.csv"
    OUTPUT_PATH = BASE_DIR / "reports" / "figures" / "yearly_sentiment_distribution.png"

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    df["review_date"] = pd.to_datetime(
        df["timestamp"], unit="ms", errors="coerce"
    )

    if df["review_date"].isna().any():
        raise ValueError("Invalid timestamp values found.")

    df["year"] = df["review_date"].dt.year

    yearly_sentiment = pd.crosstab(
        df["year"], df["sentiment"]
    )

    yearly_sentiment = yearly_sentiment[
        ["Negative", "Neutral", "Positive"]
    ]

    print("\nYEARLY SENTIMENT COUNTS")
    print("-----------------------")
    print(yearly_sentiment)

    # Grouped bar chart
    ax = yearly_sentiment.plot(
        kind="bar",
        figsize=(15, 8),
        width=0.8
    )

    # Numbers above every bar
    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.0f",
            padding=3,
            fontsize=7
        )

    ax.set_title(
        "Year-wise Smartphone Sentiment Distribution",
        fontsize=14,
        pad=18
    )
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Reviews")
    ax.legend(title="Sentiment")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    plt.xticks(rotation=45)
    plt.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.show()

    print("\nChart saved:", OUTPUT_PATH)

except Exception as error:
    print("\nERROR OCCURRED:")
    print(type(error).__name__, ":", error)

