
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "outputs" / "combined_binary_dataset.csv"
MODEL_FILE = BASE_DIR / "models_v2" / "decision_tree.joblib"
OUTPUT_DIR = BASE_DIR / "outputs" / "v2"

CHUNK_SIZE = 50000

print("=" * 70)
print("THURSDAY VALIDATION DIAGNOSTICS")
print("=" * 70)

# Load model
saved = joblib.load(MODEL_FILE)

model = saved["model"]
features = saved["features"]

print("Model loaded:", MODEL_FILE.name)

# Collect Thursday data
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

# Predictions
predictions = model.predict(X)

# Attack probabilities
probabilities = model.predict_proba(X)

attack_index = list(model.classes_).index(1)

attack_probability = probabilities[:, attack_index]

validation["Predicted"] = predictions
validation["Attack_Probability"] = attack_probability

# Category-level results
results = []

for label, group in validation.groupby("Original_Label"):

    actual_attack = int((group["Target"] == 1).sum())
    detected_attack = int(
        ((group["Target"] == 1) &
         (group["Predicted"] == 1)).sum()
    )

    total_predicted_attack = int(
        (group["Predicted"] == 1).sum()
    )

    results.append({
        "Original_Label": label,
        "Total_Records": len(group),
        "Actual_Attacks": actual_attack,
        "Detected_Attacks": detected_attack,
        "Missed_Attacks": actual_attack - detected_attack,
        "Predicted_Attacks": total_predicted_attack,
        "Attack_Recall": (
            detected_attack / actual_attack
            if actual_attack else None
        ),
        "Mean_Attack_Probability": group[
            "Attack_Probability"
        ].mean()
    })

report = pd.DataFrame(results)

report = report.sort_values(
    "Actual_Attacks",
    ascending=False
)

print("\nCATEGORY-WISE VALIDATION RESULTS")
print(report.to_string(index=False))

output_file = OUTPUT_DIR / "decision_tree_category_diagnostics.csv"

report.to_csv(output_file, index=False)

print("\nSaved:", output_file)
print("\nDiagnostic completed.")
print("=" * 70)
