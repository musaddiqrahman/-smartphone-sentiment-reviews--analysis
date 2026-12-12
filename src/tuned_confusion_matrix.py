
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import confusion_matrix

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models"
FIGURE_DIR = PROJECT_DIR / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Load test dataset
test_df = pd.read_csv(DATA_DIR / "test_data.csv")

X_test = test_df["cleaned_text"].fillna("")
y_test = test_df["sentiment"]

# Load tuned model and vectorizer
model = joblib.load(
    MODEL_DIR / "tuned_logistic_regression_model.pkl"
)

vectorizer = joblib.load(
    MODEL_DIR / "tuned_logistic_regression_tfidf_vectorizer.pkl"
)

# Generate predictions
X_test_tfidf = vectorizer.transform(X_test)
predictions = model.predict(X_test_tfidf)

# Confusion matrix
labels = ["Negative", "Neutral", "Positive"]

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

# Plot heatmap
plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels,
    linewidths=1,
    linecolor="white",
    annot_kws={"size": 13}
)

plt.title(
    "Confusion Matrix - Tuned Logistic Regression",
    fontsize=14,
    pad=18
)

plt.xlabel("Predicted Sentiment", fontsize=11, labelpad=10)
plt.ylabel("Actual Sentiment", fontsize=11, labelpad=10)

plt.tight_layout()

output_path = FIGURE_DIR / "tuned_logistic_regression_confusion_matrix.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nCONFUSION MATRIX CHART SAVED")
print(output_path)
