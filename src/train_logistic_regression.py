
import pandas as pd
import joblib
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

print("LOGISTIC REGRESSION MODEL TRAINING")
print("-" * 50)

# Load datasets
train_df = pd.read_csv(
    "data/processed/train_data.csv"
)

test_df = pd.read_csv(
    "data/processed/test_data.csv"
)

# Separate text and labels
X_train_text = train_df["cleaned_text"]
X_test_text = test_df["cleaned_text"]

y_train = train_df["sentiment"]
y_test = test_df["sentiment"]

# TF-IDF vectorization
print("\nApplying TF-IDF Vectorization...")

tfidf = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train = tfidf.fit_transform(X_train_text)
X_test = tfidf.transform(X_test_text)

print("Training reviews:", X_train.shape[0])
print("Testing reviews:", X_test.shape[0])
print("TF-IDF features:", X_train.shape[1])

# Initialize Logistic Regression
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

# Train model
print("\nTraining Logistic Regression model...")

model.fit(X_train, y_train)

print("Model training completed!")

# Predictions
y_pred = model.predict(X_test)

# Model evaluation
accuracy = accuracy_score(y_test, y_pred)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

print("\nMODEL EVALUATION")
print("-" * 50)

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Macro F1-score:", round(macro_f1, 4))

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        y_pred,
        labels=["Negative", "Neutral", "Positive"],
        zero_division=0
    )
)

print("\nCONFUSION MATRIX")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Negative", "Neutral", "Positive"]
)

print(cm)

# Create models directory
Path("models").mkdir(exist_ok=True)

# Save trained model
joblib.dump(
    model,
    "models/logistic_regression_model.pkl"
)

# Save TF-IDF vectorizer
joblib.dump(
    tfidf,
    "models/tfidf_vectorizer.pkl"
)

print("\nMODEL SAVED SUCCESSFULLY")
print("-" * 50)

print("Saved model:")
print("models/logistic_regression_model.pkl")

print("\nSaved vectorizer:")
print("models/tfidf_vectorizer.pkl")

print("\nLOGISTIC REGRESSION PROCESS COMPLETED")
