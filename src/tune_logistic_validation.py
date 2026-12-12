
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
REPORT_DIR.mkdir(exist_ok=True)

# Load training and validation datasets
train_df = pd.read_csv(DATA_DIR / "train_data_v2.csv")
val_df = pd.read_csv(DATA_DIR / "validation_data.csv")

X_train = train_df["cleaned_text"].fillna("")
y_train = train_df["sentiment"]

X_val = val_df["cleaned_text"].fillna("")
y_val = val_df["sentiment"]

print("\nLOGISTIC REGRESSION VALIDATION")
print("-" * 55)

print("Training reviews:", len(X_train))
print("Validation reviews:", len(X_val))

# TF-IDF: fit only on training data
print("\nApplying TF-IDF Vectorization...")

vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)

print("TF-IDF features:", len(vectorizer.get_feature_names_out()))

# Class weight experiments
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

best_macro_f1 = -1
best_model = None
best_weight = None

for weight in class_weight_options:

    print("\nTesting class weight:", weight)

    model = LogisticRegression(
        max_iter=1500,
        class_weight=weight,
        random_state=42
    )

    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_val_tfidf)

    accuracy = accuracy_score(y_val, predictions)

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro"
    )

    report = classification_report(
        y_val,
        predictions,
        labels=["Negative", "Neutral", "Positive"],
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

    if macro_f1 > best_macro_f1:
        best_macro_f1 = macro_f1
        best_model = model
        best_weight = weight

# Save validation results
results_df = pd.DataFrame(results)

results_path = REPORT_DIR / "logistic_validation_results.csv"
results_df.to_csv(results_path, index=False)

# Save selected model and vectorizer
joblib.dump(
    best_model,
    MODEL_DIR / "validation_selected_logistic_model.pkl"
)

joblib.dump(
    vectorizer,
    MODEL_DIR / "validation_selected_tfidf_vectorizer.pkl"
)

print("\nVALIDATION COMPARISON")
print("-" * 55)
print(results_df.to_string(index=False))

print("\nBEST VALIDATION CONFIGURATION")
print("Class weight:", best_weight)
print(f"Macro F1: {best_macro_f1:.4f}")

print("\nFILES SAVED")
print(results_path)
print("models/validation_selected_logistic_model.pkl")
print("models/validation_selected_tfidf_vectorizer.pkl")

print("\nVALIDATION EXPERIMENT COMPLETED")
