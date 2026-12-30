import os
import json
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency
from sklearn.model_selection import train_test_split

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_FILE = os.path.join(
    PROJECT_DIR,
    "Sentiment Analysis for Mental Health (dataset)",
    "preprocessed_data.csv"
)

REPORT_DIR = os.path.join(PROJECT_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

df = pd.read_csv(DATASET_FILE)
df = df.dropna(subset=["processed_text", "status"]).copy()

reference_data, comparison_data = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["status"]
)


def check_drift(reference, comparison):
    # Compare text length distributions
    reference_lengths = reference["processed_text"].astype(str).str.len()
    comparison_lengths = comparison["processed_text"].astype(str).str.len()

    ks_stat, ks_p = ks_2samp(reference_lengths, comparison_lengths)

    # Compare category distributions
    reference_counts = reference["status"].value_counts()
    comparison_counts = comparison["status"].value_counts()

    categories = sorted(set(reference_counts.index) | set(comparison_counts.index))

    observed = [
        reference_counts.reindex(categories, fill_value=0).values,
        comparison_counts.reindex(categories, fill_value=0).values
    ]

    chi_stat, chi_p, _, _ = chi2_contingency(observed)

    return {
        "text_length_p_value": float(ks_p),
        "text_length_drift": bool(ks_p < 0.05),
        "category_p_value": float(chi_p),
        "category_drift": bool(chi_p < 0.05),
        "overall_drift_detected": bool(ks_p < 0.05 or chi_p < 0.05)
    }


# Normal comparison
normal_results = check_drift(reference_data, comparison_data)

# Create simulated production data
simulated_data = comparison_data.copy()

# Simulate a change in text length
simulated_data["processed_text"] = (
    simulated_data["processed_text"].astype(str)
    + " " + ("unusualword " * 20)
)

# Simulate a change in category distribution
non_normal = simulated_data[
    simulated_data["status"] != "Normal"
]

changed_indices = non_normal.sample(
    frac=0.30,
    random_state=42
).index

simulated_data.loc[changed_indices, "status"] = "Normal"

# Check simulated production data
simulated_results = check_drift(reference_data, simulated_data)

monitoring_results = {
    "normal_comparison": normal_results,
    "simulated_drift_comparison": simulated_results,
    "note": "Simulated data was modified only for demonstrating drift detection."
}

report_path = os.path.join(REPORT_DIR, "data_drift_report.json")

with open(report_path, "w") as file:
    json.dump(monitoring_results, file, indent=4)

print("\nDATA DRIFT MONITORING RESULTS")
print("--------------------------------")
print("Normal comparison:")
print(normal_results)

print("\nSimulated drift comparison:")
print(simulated_results)

print("\nMonitoring report saved at:", report_path)