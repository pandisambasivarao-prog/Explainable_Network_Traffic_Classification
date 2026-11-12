
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "outputs" / "combined_binary_dataset.csv"
MODEL_FILE = BASE_DIR / "models_v2" / "random_forest.joblib"
OUTPUT_DIR = BASE_DIR / "outputs" / "v2"

CHUNK_SIZE = 50000

print("=" * 70)
print("RANDOM FOREST THRESHOLD ANALYSIS")
print("=" * 70)

saved = joblib.load(MODEL_FILE)

model = saved["model"]
features = saved["features"]

print("Model loaded:", MODEL_FILE.name)

frames = []

for chunk in pd.read_csv(
    DATA_FILE,
    chunksize=CHUNK_SIZE,
    low_memory=False
):
    mask = chunk["Source_File"].str.contains(
        "Thursday",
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

    frames.append(part[features + ["Target"]])

validation = pd.concat(frames, ignore_index=True)
del frames

X = validation[features]
y = validation["Target"].astype(int)

probabilities = model.predict_proba(X)

attack_index = list(model.classes_).index(1)
attack_probability = probabilities[:, attack_index]

print("\nValidation records:", len(y))
print("Actual attacks:", int((y == 1).sum()))
print("Actual benign:", int((y == 0).sum()))

# Test thresholds
thresholds = [
    0.50,
    0.30,
    0.20,
    0.10,
    0.05,
    0.02,
    0.01,
    0.005,
    0.001
]

results = []

for threshold in thresholds:

    predictions = (
        attack_probability >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y, predictions, zero_division=0
    )

    recall = recall_score(
        y, predictions, zero_division=0
    )

    f1 = f1_score(
        y, predictions, zero_division=0
    )

    false_positive_rate = (
        fp / (fp + tn) if (fp + tn) else 0
    )

    results.append({
        "Threshold": threshold,
        "True_Positive": tp,
        "False_Positive": fp,
        "False_Negative": fn,
        "True_Negative": tn,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "False_Positive_Rate": false_positive_rate,
        "Predicted_Attacks": int(predictions.sum())
    })

report = pd.DataFrame(results)

print("\nRANDOM FOREST THRESHOLD COMPARISON")
print(report.to_string(index=False))

output_file = OUTPUT_DIR / "rf_threshold_analysis.csv"

report.to_csv(output_file, index=False)

print("\nSaved:", output_file)
print("\nAnalysis completed.")
print("=" * 70)
