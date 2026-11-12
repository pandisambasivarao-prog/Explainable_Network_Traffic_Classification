
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import json

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "outputs" / "combined_binary_dataset.csv"
MODEL_FILE = BASE_DIR / "models_v2" / "random_forest.joblib"
OUTPUT_DIR = BASE_DIR / "outputs" / "v2"

CHUNK_SIZE = 50000
THRESHOLD = 0.20

print("=" * 70)
print("FINAL RANDOM FOREST TEST - FRIDAY DATA")
print("=" * 70)

# Load frozen model
saved = joblib.load(MODEL_FILE)

model = saved["model"]
features = saved["features"]

print("Model:", MODEL_FILE.name)
print("Fixed threshold:", THRESHOLD)
print("Test dataset: Friday")

# Store category-wise counts
results = {}

total_records = 0

for chunk in pd.read_csv(
    DATA_FILE,
    chunksize=CHUNK_SIZE,
    low_memory=False
):

    mask = chunk["Source_File"].str.contains(
        "Friday",
        case=False,
        na=False
    )

    part = chunk.loc[mask].copy()

    if part.empty:
        continue

    part[features] = part[features].apply(
        pd.to_numeric,
        errors="coerce"
    )

    part[features] = part[features].replace(
        [np.inf, -np.inf],
        np.nan
    )

    X = part[features]
    y = part["Target"].astype(int)

    probabilities = model.predict_proba(X)

    attack_index = list(model.classes_).index(1)

    attack_probability = probabilities[:, attack_index]

    predictions = (
        attack_probability >= THRESHOLD
    ).astype(int)

    part["Predicted"] = predictions

    total_records += len(part)

    # Aggregate results by original attack category
    for label, group in part.groupby("Original_Label"):

        actual = group["Target"].astype(int).to_numpy()
        predicted = group["Predicted"].to_numpy()

        tp = int(((actual == 1) & (predicted == 1)).sum())
        fn = int(((actual == 1) & (predicted == 0)).sum())
        fp = int(((actual == 0) & (predicted == 1)).sum())
        tn = int(((actual == 0) & (predicted == 0)).sum())

        if label not in results:
            results[label] = {
                "Total_Records": 0,
                "TP": 0,
                "FP": 0,
                "FN": 0,
                "TN": 0
            }

        results[label]["Total_Records"] += len(group)
        results[label]["TP"] += tp
        results[label]["FP"] += fp
        results[label]["FN"] += fn
        results[label]["TN"] += tn

# Build category report
rows = []

for label, values in results.items():

    tp = values["TP"]
    fp = values["FP"]
    fn = values["FN"]
    tn = values["TN"]

    actual_attacks = tp + fn

    recall = (
        tp / actual_attacks
        if actual_attacks else None
    )

    rows.append({
        "Original_Label": label,
        "Total_Records": values["Total_Records"],
        "Actual_Attacks": actual_attacks,
        "Detected_Attacks": tp,
        "Missed_Attacks": fn,
        "False_Positives": fp,
        "True_Negatives": tn,
        "Attack_Recall": recall
    })

report = pd.DataFrame(rows)

report = report.sort_values(
    "Actual_Attacks",
    ascending=False
)

# Overall metrics
TP = sum(v["TP"] for v in results.values())
FP = sum(v["FP"] for v in results.values())
FN = sum(v["FN"] for v in results.values())
TN = sum(v["TN"] for v in results.values())

precision = TP / (TP + FP) if (TP + FP) else 0
recall = TP / (TP + FN) if (TP + FN) else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) else 0
)

accuracy = (
    (TP + TN) / (TP + TN + FP + FN)
)

print("\nOVERALL FRIDAY TEST RESULTS")
print("-" * 70)

print("Total records:", total_records)
print("True positives:", TP)
print("False positives:", FP)
print("False negatives:", FN)
print("True negatives:", TN)

print(f"Accuracy: {accuracy:.6f}")
print(f"Attack Precision: {precision:.6f}")
print(f"Attack Recall: {recall:.6f}")
print(f"Attack F1-score: {f1:.6f}")

print("\nFRIDAY CATEGORY-WISE RESULTS")
print("-" * 70)
print(report.to_string(index=False))

# Save reports
report_file = OUTPUT_DIR / "friday_test_category_results.csv"

report.to_csv(report_file, index=False)

metrics = {
    "Model": "Random Forest",
    "Threshold": THRESHOLD,
    "Test_Dataset": "Friday",
    "Total_Records": total_records,
    "True_Positive": TP,
    "False_Positive": FP,
    "False_Negative": FN,
    "True_Negative": TN,
    "Accuracy": accuracy,
    "Attack_Precision": precision,
    "Attack_Recall": recall,
    "Attack_F1_Score": f1
}

metrics_file = OUTPUT_DIR / "friday_test_metrics.json"

with open(metrics_file, "w") as file:
    json.dump(metrics, file, indent=4)

print("\nSaved category report:", report_file)
print("Saved overall metrics:", metrics_file)

print("\nFINAL TEST COMPLETED")
print("=" * 70)
