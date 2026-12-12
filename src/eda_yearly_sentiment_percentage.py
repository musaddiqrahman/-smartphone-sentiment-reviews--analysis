
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

try:
    # Project paths
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_PATH = BASE_DIR / "data" / "processed" / "smartphone_reviews_final_candidate.csv"
    OUTPUT_PATH = BASE_DIR / "reports" / "figures" / "yearly_sentiment_percentage.png"

    # Check dataset
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    # Convert timestamp
    df["review_date"] = pd.to_datetime(
        df["timestamp"], unit="ms", errors="coerce"
    )

    if df["review_date"].isna().any():
        raise ValueError("Invalid timestamp values found.")

    # Extract year
    df["year"] = df["review_date"].dt.year

    # Calculate yearly sentiment percentages
    yearly_percentage = pd.crosstab(
        df["year"],
        df["sentiment"],
        normalize="index"
    ) * 100

    yearly_percentage = yearly_percentage[
        ["Negative", "Neutral", "Positive"]
    ]

    print("\nYEARLY SENTIMENT PERCENTAGES")
    print("----------------------------")
    print(yearly_percentage.round(2))

    # Create line chart
    fig, ax = plt.subplots(figsize=(15, 8))

    for sentiment in ["Negative", "Neutral", "Positive"]:

        x_values = yearly_percentage.index
        y_values = yearly_percentage[sentiment]

        ax.plot(
            x_values,
            y_values,
            marker="o",
            linewidth=2,
            markersize=6,
            label=sentiment
        )

        # Show percentage above each point
        for x, y in zip(x_values, y_values):
            ax.annotate(
                f"{y:.2f}%",
                (x, y),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=7
            )

    # Chart formatting
    ax.set_title(
        "Year-wise Smartphone Sentiment Percentage",
        fontsize=14,
        pad=20
    )

    ax.set_xlabel("Year")
    ax.set_ylabel("Percentage of Reviews (%)")

    ax.set_xticks(yearly_percentage.index)
    ax.set_xticklabels(yearly_percentage.index, rotation=45)

    ax.set_ylim(-5, 110)
    ax.legend(title="Sentiment")
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()

    # Save chart
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        OUTPUT_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print("\nChart saved:", OUTPUT_PATH)

except Exception as error:
    print("\nERROR OCCURRED:")
    print(type(error).__name__, ":", error)
