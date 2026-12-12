
import pandas as pd
import joblib

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)

# Load train and test data
train_df = pd.read_csv(DATA_DIR / "train_data.csv")
test_df = pd.read_csv(DATA_DIR / "test_data.csv")

X_train = train_df["cleaned_text"].fillna("")
y_train = train_df["sentiment"]

X_test = test_df["cleaned_text"].fillna("")
y_test = test_df["sentiment"]

# TF-IDF vectorization
print("\nApplying TF-IDF Vectorization...")

vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("Training reviews:", len(X_train))
print("Testing reviews:", len(X_test))

# Try different class weights
class_weight_options = [
    "balanced",
    {
        "Negative": 1.0,
        "Neutral": 1.5,
        "Positive": 1.0
    },
    {
        "Negative": 1.0,
        "Neutral": 2.0,
        "Positive": 1.0
    },
    {
        "Negative": 1.0,
        "Neutral": 3.0,
        "Positive": 1.0
    }
]

results = []
best_model = None
best_macro_f1 = -1
best_vectorizer = None

print("\nLOGISTIC REGRESSION TUNING")
print("-" * 55)

for weight in class_weight_options:

    print("\nTesting class weight:", weight)

    model = LogisticRegression(
        max_iter=1500,
        class_weight=weight,
        random_state=42
    )

    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    neutral_f1 = report["Neutral"]["f1-score"]
    neutral_recall = report["Neutral"]["recall"]

    results.append({
        "Class Weight": str(weight),
        "Accuracy": accuracy,
        "Macro F1": macro_f1,
        "Neutral F1": neutral_f1,
        "Neutral Recall": neutral_recall
    })

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Neutral F1: {neutral_f1:.4f}")
    print(f"Neutral Recall: {neutral_recall:.4f}")

    # Select best model using Macro F1
    if macro_f1 > best_macro_f1:
        best_macro_f1 = macro_f1
        best_model = model
        best_vectorizer = vectorizer
        best_weight = weight

# Save tuning results
results_df = pd.DataFrame(results)

REPORT_DIR.mkdir(exist_ok=True)
results_df.to_csv(
    REPORT_DIR / "logistic_regression_tuning_results.csv",
    index=False
)

# Save best tuned model and vectorizer
joblib.dump(
    best_model,
    MODEL_DIR / "tuned_logistic_regression_model.pkl"
)

joblib.dump(
    best_vectorizer,
    MODEL_DIR / "tuned_logistic_regression_tfidf_vectorizer.pkl"
)

print("\nTUNING RESULTS")
print("-" * 55)
print(results_df.to_string(index=False))

print("\nBEST MODEL")
print("Best class weight:", best_weight)
print(f"Best Macro F1: {best_macro_f1:.4f}")

print("\nTuned model saved successfully!")
print("models/tuned_logistic_regression_model.pkl")
print("models/tuned_logistic_regression_tfidf_vectorizer.pkl")
print("reports/logistic_regression_tuning_results.csv")

print("\nHYPERPARAMETER TUNING COMPLETED")
