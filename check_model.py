
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)

# 1. File paths
MODEL_PATH = Path("models/random_forest.joblib")
CSV_PATH = Path(
    "data/Friday-WorkingHours-Afternoon-DDoS.pcap_ISCX.csv"
)

# 2. Load the saved model
print("Loading saved model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not CSV_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {CSV_PATH}")

saved = joblib.load(MODEL_PATH)

model = saved["model"]
features = saved["features"]

print("Saved model classes:", model.classes_)
print("Saved feature count:", len(features))

# 3. Load the dataset
print("\nLoading dataset...")

df = pd.read_csv(CSV_PATH, low_memory=False)
df.columns = df.columns.str.strip()

if "Label" not in df.columns:
    raise ValueError("Label column not found in the dataset.")

df["Label"] = (
    df["Label"]
    .astype(str)
    .str.strip()
    .str.upper()
)

# Keep only the two expected classes
df = df[df["Label"].isin(["BENIGN", "DDOS"])].copy()

print("Available records:", len(df))
print("\nAvailable class counts:")
print(df["Label"].value_counts())

# 4. Select up to 1,000 records from each class
parts = []

for label in ["BENIGN", "DDOS"]:
    group = df[df["Label"] == label]

    if group.empty:
        print(f"WARNING: No records found for {label}.")
        continue

    selected = group.sample(
        n=min(1000, len(group)),
        random_state=42,
    )

    parts.append(selected)

if not parts:
    raise ValueError("No valid BENIGN or DDoS records found.")

sample = pd.concat(parts, ignore_index=True)
sample = sample.sample(frac=1, random_state=42).reset_index(drop=True)

# 5. Separate actual labels and input features
y_true = sample["Label"].map({
    "BENIGN": 0,
    "DDOS": 1,
})

X = sample.drop(columns=["Label"]).copy()

# Match the exact feature names and order used during training
X = X.reindex(columns=features)

# Convert features to numeric values
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors="coerce")

# Replace infinite values with missing values
X = X.replace([np.inf, -np.inf], np.nan)

print("\nDiagnostic sample size:", len(sample))
print("Feature columns supplied:", X.shape[1])

# 6. Predict classes and DDoS probabilities
print("\nRunning predictions...")

predictions = model.predict(X)
probabilities = model.predict_proba(X)

classes = list(model.classes_)

if 0 not in classes or 1 not in classes:
    raise ValueError(
        f"Expected model classes 0 and 1, but found {classes}"
    )

ddos_index = classes.index(1)
ddos_probability = probabilities[:, ddos_index]

# 7. Display actual and predicted class counts
print("\n========== ACTUAL LABEL COUNTS ==========")

print(
    y_true.value_counts()
    .sort_index()
    .rename(index={0: "BENIGN", 1: "DDoS"})
)

print("\n========== PREDICTED LABEL COUNTS ==========")

print(
    pd.Series(predictions)
    .value_counts()
    .sort_index()
    .rename(index={0: "BENIGN", 1: "DDoS"})
)

# 8. Classification metrics
print("\n========== CONFUSION MATRIX ==========")
print("Rows = Actual; Columns = Predicted")
print("Order: BENIGN, DDoS")

cm = confusion_matrix(
    y_true,
    predictions,
    labels=[0, 1],
)

print(cm)

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_true,
        predictions,
        labels=[0, 1],
        target_names=["BENIGN", "DDoS"],
        zero_division=0,
        digits=4,
    )
)

print(
    "Accuracy:",
    round(accuracy_score(y_true, predictions), 4),
)

# 9. DDoS probability statistics by actual class
print("\n========== DDOS PROBABILITY SUMMARY ==========")

probability_df = pd.DataFrame({
    "Actual": y_true.map({
        0: "BENIGN",
        1: "DDoS",
    }).to_numpy(),
    "DDoS_Probability_%": ddos_probability * 100,
})

print(
    probability_df.groupby("Actual")["DDoS_Probability_%"]
    .describe()
    .round(4)
)

# 10. Compare actual and predicted classes
print("\n========== ACTUAL VS PREDICTED ==========")

comparison = pd.crosstab(
    y_true.map({0: "BENIGN", 1: "DDoS"}),
    pd.Series(predictions).map({
        0: "BENIGN",
        1: "DDoS",
    }),
    rownames=["Actual"],
    colnames=["Predicted"],
)

print(comparison)

# 11. Display the first 20 results
print("\n========== FIRST 20 PREDICTIONS ==========")

results = pd.DataFrame({
    "Actual": y_true.map({
        0: "BENIGN",
        1: "DDoS",
    }),
    "Predicted": pd.Series(predictions).map({
        0: "BENIGN",
        1: "DDoS",
    }),
    "DDoS_Probability_%": np.round(
        ddos_probability * 100, 4
    ),
})

print(results.head(20).to_string(index=False))

# 12. Save diagnostic results
output_path = Path("outputs")
output_path.mkdir(parents=True, exist_ok=True)

results.to_csv(
    output_path / "model_diagnostic_results.csv",
    index=False,
)

print("\nSUCCESS!")
print("Diagnostic results saved to:")
print(output_path / "model_diagnostic_results.csv")

print(
    "\nNote: These rows come from the same dataset used for training. "
    "This is a diagnostic test, not an independent evaluation."
)
