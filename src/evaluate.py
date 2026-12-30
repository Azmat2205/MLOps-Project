import os
import json
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Project paths
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_FILE = os.path.join(
    PROJECT_DIR,
    "Sentiment Analysis for Mental Health (dataset)",
    "preprocessed_data.csv"
)

MODEL_FILE = os.path.join(
    PROJECT_DIR,
    "models",
    "mental_health_final_pipeline.pkl"
)

REPORT_DIR = os.path.join(PROJECT_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

# Load data and model
df = pd.read_csv(DATASET_FILE)
df = df.dropna(subset=["processed_text", "status"]).copy()
df["processed_text"] = df["processed_text"].astype(str).str.strip()
df = df[df["processed_text"] != ""]

X = df["processed_text"]
y = df["status"]

# Reproduce the original test split
_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = joblib.load(MODEL_FILE)

# Evaluate model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")

# Save metrics
metrics = {
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1)
}

metrics_file = os.path.join(REPORT_DIR, "metrics.json")

with open(metrics_file, "w") as f:
    json.dump(metrics, f, indent=4)

# Save classification report
report = classification_report(y_test, y_pred)

report_file = os.path.join(REPORT_DIR, "classification_report.txt")

with open(report_file, "w") as f:
    f.write(report)

# Display results
print("\nModel Evaluation Completed!")
print("---------------------------")
print("Accuracy:", round(accuracy, 4))
print("Macro F1 Score:", round(macro_f1, 4))
print("\nClassification Report:")
print(report)
print("Metrics saved at:", metrics_file)
print("Report saved at:", report_file)