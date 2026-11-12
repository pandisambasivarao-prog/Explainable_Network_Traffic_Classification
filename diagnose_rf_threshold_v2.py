
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "outputs" / "combined_binary_dataset.csv"
MODEL_FILE = BASE_DIR / "models_v2" / "random_forest.joblib"
OUTPUT_DIR = BASE_DIR / "outputs" / "v2"

CHUNK_SIZE = 50000
THRESHOLD = 0.20

print("=" * 70)
print("RANDOM FOREST CATEGORY-WISE DIAGNOSTICS")
print("=" * 70)

# Load model
saved = joblib.load(MODEL_FILE)

model = saved["model"]
features = saved["features"]

print("Model loaded:", MODEL_FILE.name)
print("Decision threshold:", THRESHOLD)

# Load Thursday validation records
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

    frames.append(
        part[features + ["Target", "Original_Label"]]
    )

validation = pd.concat(frames, ignore_index=True)
del frames

X = validation[features]
y = validation["Target"].astype(int)

# Predict attack probabilities
probabilities = model.predict_proba(X)

attack_index = list(model.classes_).index(1)
attack_probability = probabilities[:, attack_index]

# Apply selected threshold
predictions = (
    attack_probability >= THRESHOLD
).astype(int)

validation["Predicted"] = predictions
validation["Attack_Probability"] = attack_probability

# Overall metrics
tn, fp, fn, tp = confusion_matrix(
    y,
    predictions,
    labels=[0, 1]
).ravel()

print("\nOVERALL RESULTS")
print("Total records:", len(validation))
print("True positives:", tp)
print("False positives:", fp)
print("False negatives:", fn)
print("True negatives:", tn)

print("\nCATEGORY-WISE RESULTS")

results = []

for label, group in validation.groupby("Original_Label"):

    actual_attacks = int((group["Target"] == 1).sum())

    detected_attacks = int(
        (
            (group["Target"] == 1) &
            (group["Predicted"] == 1)
        ).sum()
    )

    missed_attacks = actual_attacks - detected_attacks

    false_positives = int(
        (
            (group["Target"] == 0) &
            (group["Predicted"] == 1)
        ).sum()
    )

    results.append({
        "Original_Label": label,
        "Total_Records": len(group),
        "Actual_Attacks": actual_attacks,
        "Detected_Attacks": detected_attacks,
        "Missed_Attacks": missed_attacks,
        "False_Positives": false_positives,
        "Attack_Recall": (
            detected_attacks / actual_attacks
            if actual_attacks else None
        )
    })

report = pd.DataFrame(results)

report = report.sort_values(
    "Actual_Attacks",
    ascending=False
)

print(report.to_string(index=False))

output_file = OUTPUT_DIR / "rf_category_diagnostics_threshold_020.csv"

report.to_csv(output_file, index=False)

print("\nSaved:", output_file)
print("\nDiagnostic completed.")
print("=" * 70)
