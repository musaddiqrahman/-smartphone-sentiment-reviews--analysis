
import pandas as pd
import joblib

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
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

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# Load training and validation datasets
train_df = pd.read_csv(DATA_DIR / "train_data_v2.csv")
val_df = pd.read_csv(DATA_DIR / "validation_data.csv")

# Combine training and validation data
combined_df = pd.concat(
    [train_df, val_df],
    ignore_index=True
)

X_train = combined_df["cleaned_text"].fillna("")
y_train = combined_df["sentiment"]

print("\nFINAL MODEL TRAINING")
print("-" * 55)

print("Training reviews:", len(X_train))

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

print("TF-IDF features:", len(vectorizer.get_feature_names_out()))

# Selected configuration from validation
class_weights = {
    "Negative": 1.0,
    "Neutral": 3.0,
    "Positive": 1.0
}

# Train final model
print("\nTraining Logistic Regression...")

final_model = LogisticRegression(
    max_iter=1500,
    class_weight=class_weights,
    random_state=42
)

final_model.fit(X_train_tfidf, y_train)

print("Final model training completed!")

# Save model and vectorizer
model_path = MODEL_DIR / "final_logistic_regression_model.pkl"
vectorizer_path = MODEL_DIR / "final_tfidf_vectorizer.pkl"

joblib.dump(final_model, model_path)
joblib.dump(vectorizer, vectorizer_path)

print("\nFINAL MODEL SAVED SUCCESSFULLY")
print(model_path)
print(vectorizer_path)

print("\nTRAINING DATA SENTIMENT DISTRIBUTION")
print(y_train.value_counts())

print("\nFINAL MODEL TRAINING COMPLETED")
