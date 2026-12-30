import os
import json
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_FILE = os.path.join(
    PROJECT_DIR,
    "Sentiment Analysis for Mental Health (dataset)",
    "preprocessed_data.csv"
)

MODEL_DIR = os.path.join(PROJECT_DIR, "models")
MODEL_FILE = os.path.join(
    MODEL_DIR, "mental_health_final_pipeline.pkl"
)

REPORT_DIR = os.path.join(PROJECT_DIR, "reports")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# Load dataset
df = pd.read_csv(DATASET_FILE)
df = df.dropna(subset=["processed_text", "status"]).copy()
df["processed_text"] = df["processed_text"].astype(str).str.strip()
df = df[df["processed_text"] != ""]

X = df["processed_text"]
y = df["status"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create machine learning pipeline
final_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# Train model
final_pipeline.fit(X_train, y_train)

# Save trained model
joblib.dump(final_pipeline, MODEL_FILE)

# Save training summary
summary = {
    "total_records": int(len(df)),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "model": "Balanced Logistic Regression",
    "max_features": 10000,
    "ngram_range": "(1, 2)",
    "class_weight": "balanced",
    "random_state": 42
}

with open(
    os.path.join(REPORT_DIR, "training_summary.json"), "w"
) as f:
    json.dump(summary, f, indent=4)

print("Model training completed successfully!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Model saved:", MODEL_FILE)
print("Training summary saved successfully!")