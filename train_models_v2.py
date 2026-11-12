
from pathlib import Path
import gc
import json
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# =========================================================
# 1. PATHS AND SETTINGS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

TRAIN_FILE = BASE_DIR / "outputs" / "train_sample_v2.csv"
DATA_FILE = BASE_DIR / "outputs" / "combined_binary_dataset.csv"

MODEL_DIR = BASE_DIR / "models_v2"
OUTPUT_DIR = BASE_DIR / "outputs" / "v2"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CHUNK_SIZE = 50000

# =========================================================
# 2. LOAD TRAINING SAMPLE
# =========================================================

print("=" * 70)
print("EXPLAINABLE NETWORK TRAFFIC CLASSIFICATION")
print("MODEL TRAINING V2")
print("=" * 70)

if not TRAIN_FILE.exists():
    raise FileNotFoundError(TRAIN_FILE)

if not DATA_FILE.exists():
    raise FileNotFoundError(DATA_FILE)

train_df = pd.read_csv(TRAIN_FILE, low_memory=False)

metadata = ["Target", "Original_Label", "Source_File"]
features = [c for c in train_df.columns if c not in metadata]

if len(features) != 78:
    raise ValueError(
        f"Expected 78 features, found {len(features)}"
    )

X_train = train_df[features].copy()
y_train = train_df["Target"].astype(int)

# Ensure numeric features and replace infinity
X_train = X_train.apply(pd.to_numeric, errors="coerce")
X_train = X_train.replace([np.inf, -np.inf], np.nan)

print("\nTRAINING DATA")
print("Rows:", len(X_train))
print("Features:", len(features))
print("Class distribution:")
print(y_train.value_counts().sort_index())

# =========================================================
# 3. LOAD THURSDAY VALIDATION DATA IN CHUNKS
# =========================================================

print("\nLoading Thursday validation data...")

validation_frames = []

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

    validation_frames.append(
        part[features + ["Target", "Original_Label"]]
    )

    del part, chunk

    gc.collect()

if not validation_frames:
    raise ValueError("No Thursday validation records found.")

validation_df = pd.concat(
    validation_frames,
    ignore_index=True
)

del validation_frames
gc.collect()

X_val = validation_df[features]
y_val = validation_df["Target"].astype(int)

print("\nVALIDATION DATA")
print("Rows:", len(X_val))
print("Features:", len(features))
print("Class distribution:")
print(y_val.value_counts().sort_index())

if set(y_val.unique()) != {0, 1}:
    raise ValueError("Validation data must contain both classes.")

# =========================================================
# 4. DEFINE MODELS
# =========================================================

models = {

    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", DecisionTreeClassifier(
            max_depth=15,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ]),

    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])
}

# =========================================================
# 5. TRAIN AND VALIDATE
# =========================================================

results = []
saved_models = {}

for name, model in models.items():

    print("\n" + "=" * 70)
    print("TRAINING:", name)
    print("=" * 70)

    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    print("Training completed.")
    print("Training time:", round(training_time, 2), "seconds")

    print("\nValidating model...")

    y_pred = model.predict(X_val)

    accuracy = accuracy_score(y_val, y_pred)

    precision = precision_score(
        y_val, y_pred, pos_label=1, zero_division=0
    )

    recall = recall_score(
        y_val, y_pred, pos_label=1, zero_division=0
    )

    f1 = f1_score(
        y_val, y_pred, pos_label=1, zero_division=0
    )

    cm = confusion_matrix(y_val, y_pred, labels=[0, 1])

    print("\nVALIDATION METRICS")
    print("Accuracy:", round(accuracy, 6))
    print("Attack Precision:", round(precision, 6))
    print("Attack Recall:", round(recall, 6))
    print("Attack F1-score:", round(f1, 6))

    print("\nConfusion Matrix")
    print("Rows = Actual [Benign, Attack]")
    print("Columns = Predicted [Benign, Attack]")
    print(cm)

    print("\nClassification Report")
    print(classification_report(
        y_val,
        y_pred,
        labels=[0, 1],
        target_names=["BENIGN", "ATTACK"],
        zero_division=0
    ))

    # Save model separately
    model_filename = (
        name.lower().replace(" ", "_") + ".joblib"
    )

    model_path = MODEL_DIR / model_filename

    joblib.dump({
        "model": model,
        "features": features,
        "class_names": {
            0: "BENIGN",
            1: "ATTACK"
        },
        "task": "Binary classification",
        "split_strategy": (
            "Train Monday-Wednesday; "
            "validate Thursday; test Friday"
        ),
        "training_sample_size": len(X_train),
        "training_class_counts": {
            str(k): int(v)
            for k, v in y_train.value_counts().items()
        },
        "validation_size": len(X_val),
        "random_state": RANDOM_STATE
    }, model_path)

    saved_models[name] = str(model_path)

    # Save classification report
    report = classification_report(
        y_val,
        y_pred,
        labels=[0, 1],
        target_names=["BENIGN", "ATTACK"],
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        OUTPUT_DIR /
        f"{name.lower().replace(' ', '_')}_report.csv"
    )

    # Save confusion matrix
    plt.figure(figsize=(6, 5))

    plt.imshow(cm, interpolation="nearest")
    plt.title(f"{name} - Validation Confusion Matrix")
    plt.colorbar()

    plt.xticks([0, 1], ["BENIGN", "ATTACK"])
    plt.yticks([0, 1], ["BENIGN", "ATTACK"])

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    for i in range(2):
        for j in range(2):
            plt.text(
                j, i, str(cm[i, j]),
                ha="center",
                va="center"
            )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        f"{name.lower().replace(' ', '_')}_confusion_matrix.png",
        dpi=150
    )

    plt.close()

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Attack_Precision": precision,
        "Attack_Recall": recall,
        "Attack_F1": f1,
        "Training_Time_Seconds": training_time
    })

    del y_pred, cm, report
    gc.collect()

# =========================================================
# 6. SAVE MODEL COMPARISON
# =========================================================

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="Attack_F1",
    ascending=False
)

comparison.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("MODEL COMPARISON - THURSDAY VALIDATION")
print("=" * 70)

print(comparison.to_string(index=False))

print("\nSaved model files:")
for name, path in saved_models.items():
    print(name, ":", path)

print("\nComparison saved:", OUTPUT_DIR / "model_comparison.csv")

# =========================================================
# 7. SELECT PROVISIONAL MODEL
# =========================================================

best_model_name = comparison.iloc[0]["Model"]

selection = {
    "provisional_best_model": best_model_name,
    "selection_metric": "Attack F1-score",
    "validation_file": "Thursday capture files",
    "test_data_used": False
}

with open(
    OUTPUT_DIR / "model_selection.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(selection, f, indent=4)

print("\nPROVISIONAL BEST MODEL:", best_model_name)
print("This selection is based on Thursday validation only.")
print("Friday test data has NOT been used.")

print("\nMODEL TRAINING V2 COMPLETED")
print("=" * 70)
