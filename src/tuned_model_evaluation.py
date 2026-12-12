
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

# Load test data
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

# Transform test reviews
X_test_tfidf = vectorizer.transform(X_test)

# Predictions
predictions = model.predict(X_test_tfidf)

# Evaluation
accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print("\nTUNED LOGISTIC REGRESSION EVALUATION")
print("-" * 55)

print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Macro F1-score: {macro_f1:.4f}")

print("\nCLASSIFICATION REPORT")
print("-" * 55)

report = classification_report(
    y_test,
    predictions,
    labels=["Negative", "Neutral", "Positive"],
    zero_division=0
)

print(report)

# Confusion matrix
labels = ["Negative", "Neutral", "Positive"]

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

print("\nCONFUSION MATRIX")
print("-" * 55)
print(cm)

# Save classification report
report_dict = classification_report(
    y_test,
    predictions,
    labels=labels,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report_dict).transpose()

REPORT_DIR.mkdir(exist_ok=True)

report_df.to_csv(
    REPORT_DIR / "tuned_model_classification_report.csv"
)

print("\nREPORT SAVED:")
print("reports/tuned_model_classification_report.csv")

print("\nTUNED MODEL EVALUATION COMPLETED")
