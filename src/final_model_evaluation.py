
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Load untouched final test dataset
test_df = pd.read_csv(
    DATA_DIR / "final_test_data.csv"
)

X_test = test_df["cleaned_text"].fillna("")
y_test = test_df["sentiment"]

print("\nFINAL MODEL EVALUATION")
print("=" * 60)
print("Final test reviews:", len(test_df))

# Load final trained model and vectorizer
model = joblib.load(
    MODEL_DIR / "final_logistic_regression_model.pkl"
)

vectorizer = joblib.load(
    MODEL_DIR / "final_tfidf_vectorizer.pkl"
)

# Transform test reviews
X_test_tfidf = vectorizer.transform(X_test)

# Generate predictions
predictions = model.predict(X_test_tfidf)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, predictions)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print("\nOVERALL PERFORMANCE")
print("-" * 60)
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Macro F1-score: {macro_f1:.4f}")

# Classification report
labels = ["Negative", "Neutral", "Positive"]

report = classification_report(
    y_test,
    predictions,
    labels=labels,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print("-" * 60)
print(report)

# Save classification report
report_dict = classification_report(
    y_test,
    predictions,
    labels=labels,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report_dict).transpose()

report_path = REPORT_DIR / "final_classification_report.csv"
report_df.to_csv(report_path)

# Confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

print("\nCONFUSION MATRIX")
print("-" * 60)
print(cm)

# Save confusion matrix values
cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

cm_path = REPORT_DIR / "final_confusion_matrix.csv"
cm_df.to_csv(cm_path)

# Create confusion matrix chart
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
    "Final Confusion Matrix - Logistic Regression",
    fontsize=14,
    pad=18
)

plt.xlabel("Predicted Sentiment", fontsize=11, labelpad=10)
plt.ylabel("Actual Sentiment", fontsize=11, labelpad=10)

plt.tight_layout()

chart_path = FIGURE_DIR / "final_confusion_matrix.png"

plt.savefig(
    chart_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nFILES SAVED SUCCESSFULLY")
print(report_path)
print(cm_path)
print(chart_path)

print("\nFINAL MODEL EVALUATION COMPLETED")
