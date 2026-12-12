
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Model evaluation results
results = {
    "Model": [
        "Logistic Regression",
        "Naive Bayes",
        "Linear SVM"
    ],
    "Accuracy": [
        0.8300,
        0.8547,
        0.8502
    ],
    "Macro F1": [
        0.6973,
        0.6258,
        0.6893
    ],
    "Negative F1": [
        0.81,
        0.82,
        0.81
    ],
    "Neutral F1": [
        0.36,
        0.14,
        0.33
    ],
    "Positive F1": [
        0.92,
        0.92,
        0.93
    ]
}

df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print("-" * 60)
print(df.to_string(index=False))

# Save comparison table
csv_path = REPORT_DIR / "model_comparison.csv"
df.to_csv(csv_path, index=False)

# Chart 1: Accuracy and Macro F1
ax = df.plot(
    x="Model",
    y=["Accuracy", "Macro F1"],
    kind="bar",
    figsize=(10, 6),
    width=0.75
)

ax.set_title("Model Accuracy vs Macro F1", fontsize=14, pad=15)
ax.set_xlabel("Machine Learning Models")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
ax.legend(title="Evaluation Metrics")
ax.tick_params(axis="x", rotation=10)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", padding=3, fontsize=9)

plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "model_accuracy_macro_f1.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# Chart 2: F1-score by sentiment class
ax = df.plot(
    x="Model",
    y=["Negative F1", "Neutral F1", "Positive F1"],
    kind="bar",
    figsize=(10, 6),
    width=0.75
)

ax.set_title("F1-score Comparison by Sentiment Class", fontsize=14, pad=15)
ax.set_xlabel("Machine Learning Models")
ax.set_ylabel("F1-score")
ax.set_ylim(0, 1)
ax.legend(title="Sentiment Class")
ax.tick_params(axis="x", rotation=10)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", padding=3, fontsize=9)

plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "model_class_f1_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nFILES SAVED SUCCESSFULLY")
print("Table:", csv_path)
print("Chart 1:", FIGURE_DIR / "model_accuracy_macro_f1.png")
print("Chart 2:", FIGURE_DIR / "model_class_f1_comparison.png")

print("\nMODEL COMPARISON COMPLETED")
