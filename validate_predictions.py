
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = (
    BASE_DIR / "data" /
    "Friday-WorkingHours-Afternoon-DDoS.pcap_ISCX.csv"
)
MODEL_FILE = BASE_DIR / "models" / "random_forest.joblib"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# 1. Load saved model and its feature list
saved = joblib.load(MODEL_FILE)
model = saved["model"]
features = saved["features"]

# 2. Load original CSV
df = pd.read_csv(DATA_FILE, low_memory=False)
df.columns = df.columns.str.strip()

if "Label" not in df.columns:
    raise ValueError("The dataset does not contain a Label column.")

# 3. Normalize labels and keep BENIGN and DDoS only
labels = df["Label"].astype(str).str.strip().str.upper()
mask = labels.isin(["BENIGN", "DDOS"])

df = df.loc[mask].copy()
labels = labels.loc[mask]

if df.empty:
    raise ValueError(
        "No BENIGN or DDoS rows found. Check the dataset filename and labels."
    )

# Use a fixed, reproducible sample of up to 10,000 rows
sample_size = min(10000, len(df))
df = df.sample(n=sample_size, random_state=42)
labels = df["Label"].astype(str).str.strip().str.upper()

# 4. Actual labels: BENIGN=0, DDoS=1
y_true = (labels == "DDOS").astype(int).to_numpy()

# 5. Prepare the exact 78 features used by the model
X = df.drop(columns=["Label"], errors="ignore")
X.columns = X.columns.str.strip()
X = X.apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)
X = X.reindex(columns=features)

# 6. Predict
y_pred = np.asarray(model.predict(X)).astype(int)

# 7. Metrics
print("\n--- Random Forest Validation ---")
print("Rows evaluated:", len(y_true))
print("Actual BENIGN:", int((y_true == 0).sum()))
print("Actual DDoS:", int((y_true == 1).sum()))

print("\nAccuracy :", round(accuracy_score(y_true, y_pred), 4))
print("Precision:", round(precision_score(
    y_true, y_pred, zero_division=0
), 4))
print("Recall   :", round(recall_score(
    y_true, y_pred, zero_division=0
), 4))
print("F1-score :", round(f1_score(
    y_true, y_pred, zero_division=0
), 4))

print("\nClassification report:")
print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["BENIGN", "DDoS"],
    zero_division=0,
))

# 8. Confusion matrix
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
print("Confusion matrix (actual rows, predicted columns):")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["BENIGN", "DDoS"],
)
disp.plot(values_format="d")
plt.title("Random Forest - Friday DDoS Dataset")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "validation_confusion_matrix.png")
plt.close()

# 9. Save actual-versus-predicted results
results = pd.DataFrame({
    "Actual Label": labels.to_numpy(),
    "Actual Class": y_true,
    "Predicted Class": y_pred,
    "Prediction Correct": (y_true == y_pred),
})
results["Predicted Label"] = results["Predicted Class"].map({
    0: "BENIGN",
    1: "DDoS",
})

results.to_csv(
    OUTPUT_DIR / "validation_results.csv",
    index=False,
)

print("\nSaved outputs:")
print(OUTPUT_DIR / "validation_results.csv")
print(OUTPUT_DIR / "validation_confusion_matrix.png")
