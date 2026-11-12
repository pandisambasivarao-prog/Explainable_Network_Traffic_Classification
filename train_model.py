
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

warnings.filterwarnings("ignore")

# 1. Create output folders
DATA_PATH = Path("data/Friday-WorkingHours-Afternoon-DDoS.pcap_ISCX.csv")
OUTPUT_DIR = Path("outputs")
MODEL_DIR = Path("models")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load dataset
print("Loading dataset...")
df = pd.read_csv(DATA_PATH, low_memory=False)
df.columns = df.columns.str.strip()

if "Label" not in df.columns:
    raise ValueError("Label column not found.")

df["Label"] = df["Label"].astype(str).str.strip().str.upper()
df = df[df["Label"].isin(["BENIGN", "DDOS"])].copy()
df["Label"] = df["Label"].map({"BENIGN": 0, "DDOS": 1})

print("Dataset loaded:", df.shape)
print("Labels: 0 = BENIGN, 1 = DDoS")

# 3. Prepare features
X = df.drop(columns=["Label"]).copy()
y = df["Label"].astype(int)

for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors="coerce")

X = X.replace([np.inf, -np.inf], np.nan)

# Remove columns containing only missing values
empty_columns = X.columns[X.isna().all()].tolist()
if empty_columns:
    print("Removing empty columns:", empty_columns)
    X = X.drop(columns=empty_columns)

# 4. Select a balanced sample for faster training
data = X.copy()
data["Label"] = y

samples_per_class = 20000
parts = []

for label in sorted(data["Label"].unique()):
    group = data[data["Label"] == label]
    parts.append(
        group.sample(
            n=min(samples_per_class, len(group)),
            random_state=42
        )
    )

data = pd.concat(parts).sample(frac=1, random_state=42)

X = data.drop(columns=["Label"])
y = data["Label"].astype(int)

print("Selected records:", len(data))
print(y.value_counts().rename(index={0: "BENIGN", 1: "DDoS"}))

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 6. Define machine-learning models
models = {
    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", DecisionTreeClassifier(
            max_depth=15,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])
}

# 7. Train and evaluate
results = []
feature_importance = None

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        )
    })

    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["BENIGN", "DDoS"],
        zero_division=0
    ))

    # Save trained model and feature names
    filename = name.lower().replace(" ", "_") + ".joblib"
    joblib.dump(
        {"model": model, "features": X.columns.tolist()},
        MODEL_DIR / filename
    )

    # Save confusion matrix
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["BENIGN", "DDoS"]
    )
    display.plot(values_format="d")
    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / (name.lower().replace(" ", "_")
                      + "_confusion_matrix.png")
    )
    plt.close()

    # Save classification report
    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["BENIGN", "DDoS"],
        zero_division=0,
        output_dict=True
    )
    pd.DataFrame(report).transpose().to_csv(
        OUTPUT_DIR / (name.lower().replace(" ", "_") + "_report.csv")
    )

    # Explain Random Forest predictions globally
    if name == "Random Forest":
        classifier = model.named_steps["classifier"]
        feature_importance = pd.DataFrame({
            "Feature": X.columns,
            "Importance": classifier.feature_importances_
        }).sort_values("Importance", ascending=False)

        feature_importance.to_csv(
            OUTPUT_DIR / "feature_importance.csv",
            index=False
        )

# 8. Save model comparison
results_df = pd.DataFrame(results).sort_values(
    "F1 Score", ascending=False
)
results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(
    index=False,
    float_format=lambda value: f"{value:.4f}"
))

# 9. Plot the top 15 important features
if feature_importance is not None:
    top_features = feature_importance.head(15).sort_values(
        "Importance", ascending=True
    )

    plt.figure(figsize=(10, 7))
    plt.barh(top_features["Feature"], top_features["Importance"])
    plt.xlabel("Feature Importance")
    plt.title("Random Forest: Top 15 Important Features")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_features.png")
    plt.close()

    print("\nTop 10 important features:")
    print(feature_importance.head(10).to_string(index=False))

print("\nSUCCESS! Training and evaluation completed.")
print("Results saved in the outputs folder.")
print("Models saved in the models folder.")
