from pathlib import Path
import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "outputs" / "combined_binary_dataset.csv"
MODEL_FILE = BASE_DIR / "models_v2" / "decision_tree.joblib"

saved = joblib.load(MODEL_FILE)
model = saved["model"]
features = saved["features"]

frames = []

for chunk in pd.read_csv(DATA_FILE, chunksize=50000, low_memory=False):

    mask = chunk["Source_File"].str.contains(
        "Thursday", case=False, na=False
    )

    part = chunk.loc[mask].copy()

    if part.empty:
        continue

    part[features] = part[features].apply(
        pd.to_numeric, errors="coerce"
    )

    part[features] = part[features].replace(
        [np.inf, -np.inf], np.nan
    )

    frames.append(part[features + ["Target"]])

validation = pd.concat(frames, ignore_index=True)

X = validation[features]
y = validation["Target"].astype(int)

probabilities = model.predict_proba(X)
attack_index = list(model.classes_).index(1)
attack_probability = probabilities[:, attack_index]

predictions = model.predict(X)

print("=" * 65)
print("PROBABILITY DISTRIBUTION")
print("=" * 65)

distribution = pd.DataFrame({
    "Probability": attack_probability,
    "Actual": y
})

print("\nUnique probability values and record counts:")

print(
    distribution.groupby("Probability")
    .agg(
        Total_Records=("Actual", "size"),
        Actual_Attacks=("Actual", "sum")
    )
    .to_string()
)

print("\nRecords with probability exactly 0.50:",
      int(np.sum(attack_probability == 0.50)))

print("Predictions differing between predict() and >= 0.50:",
      int(np.sum(predictions != (attack_probability >= 0.50).astype(int))))

print("\nCompleted.")