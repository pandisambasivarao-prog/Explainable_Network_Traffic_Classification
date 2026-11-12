
from pathlib import Path
import pandas as pd
import numpy as np

# =====================================================
# 1. PROJECT SETTINGS
# =====================================================

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "combined_binary_dataset.csv"
SUMMARY_FILE = OUTPUT_DIR / "combined_label_summary.csv"

CHUNK_SIZE = 50000

print("=" * 70)
print("CIC-IDS2017 BINARY DATASET PREPARATION")
print("=" * 70)

# =====================================================
# 2. FIND DATASET FILES
# =====================================================

csv_files = sorted(DATA_DIR.glob("*.csv"))

if len(csv_files) != 8:
    raise ValueError(
        f"Expected 8 CSV files, but found {len(csv_files)}."
    )

print("\nCSV files found:", len(csv_files))

# =====================================================
# 3. VERIFY FEATURE SCHEMA
# =====================================================

reference_features = None

for file in csv_files:

    columns = pd.read_csv(
        file,
        nrows=0
    ).columns.str.strip().tolist()

    if "Label" not in columns:
        raise ValueError(f"Label column missing: {file.name}")

    features = [c for c in columns if c != "Label"]

    if reference_features is None:
        reference_features = features

    elif set(features) != set(reference_features):
        raise ValueError(
            f"Feature mismatch found in {file.name}"
        )

print("Common feature count:", len(reference_features))

# =====================================================
# 4. INITIALIZE OUTPUT
# =====================================================

if OUTPUT_FILE.exists():
    OUTPUT_FILE.unlink()

total_rows = 0
benign_rows = 0
attack_rows = 0

missing_feature_rows = 0
all_missing_rows_removed = 0
label_summary = {}

# =====================================================
# 5. PROCESS ALL DATASET FILES
# =====================================================

for file in csv_files:

    print("\nProcessing:", file.name)

    file_rows = 0

    for chunk in pd.read_csv(
        file,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        chunk.columns = chunk.columns.str.strip()

        # ---------------------------------------------
        # Preserve original labels
        # ---------------------------------------------

        original_labels = (
            chunk["Label"]
            .astype("string")
            .str.strip()
        )

        # Remove missing labels
        valid = (
            original_labels.notna()
            & (original_labels != "")
        )

        chunk = chunk.loc[valid].copy()
        original_labels = original_labels.loc[valid]

        # ---------------------------------------------
        # Count original attack categories
        # ---------------------------------------------

        counts = original_labels.value_counts()

        for label, count in counts.items():

            label_summary[label] = (
                label_summary.get(label, 0)
                + int(count)
            )

        # ---------------------------------------------
        # Create binary classification target
        # ---------------------------------------------

        normalized = original_labels.str.upper()

        chunk["Original_Label"] = original_labels

        chunk["Target"] = (
            normalized != "BENIGN"
        ).astype("int8")

        # ---------------------------------------------
        # Add source filename
        # ---------------------------------------------

        chunk["Source_File"] = file.name

        # ---------------------------------------------
        # Keep consistent feature order
        # ---------------------------------------------

        chunk = chunk[
            reference_features
            + ["Original_Label", "Target", "Source_File"]
        ]

        # ---------------------------------------------
        # Convert features to numeric
        # ---------------------------------------------

        chunk[reference_features] = chunk[
            reference_features
        ].apply(
            pd.to_numeric,
            errors="coerce"
        )

        # Replace infinity with NaN
        chunk[reference_features] = (
            chunk[reference_features]
            .replace([np.inf, -np.inf], np.nan)
        )

        # Count rows containing missing features
        missing_feature_rows += int(
            chunk[reference_features].isna().any(axis=1).sum()
        )

        # Remove rows where all features are missing
        before = len(chunk)

        chunk = chunk.dropna(
            subset=reference_features,
            how="all"
        )

        all_missing_rows_removed += before - len(chunk)

        # ---------------------------------------------
        # Count binary classes
        # ---------------------------------------------

        benign_rows += int(
            (chunk["Target"] == 0).sum()
        )

        attack_rows += int(
            (chunk["Target"] == 1).sum()
        )

        total_rows += len(chunk)
        file_rows += len(chunk)

        # ---------------------------------------------
        # Save processed records
        # ---------------------------------------------

        chunk.to_csv(
            OUTPUT_FILE,
            mode="a",
            header=not OUTPUT_FILE.exists(),
            index=False
        )

    print("Retained rows from file:", file_rows)

# =====================================================
# 6. SAVE ORIGINAL LABEL SUMMARY
# =====================================================

summary = pd.DataFrame(
    list(label_summary.items()),
    columns=["Original_Label", "Count"]
)

summary = summary.sort_values(
    "Count",
    ascending=False
)

summary.to_csv(
    SUMMARY_FILE,
    index=False
)

# =====================================================
# 7. FINAL DATASET REPORT
# =====================================================

print("\n" + "=" * 70)
print("DATASET PREPARATION COMPLETED")
print("=" * 70)

print("Total retained records:", total_rows)
print("Benign records:", benign_rows)
print("Attack records:", attack_rows)

print(
    "Rows containing missing feature values:",
    missing_feature_rows
)

print(
    "Rows removed because all features were missing:",
    all_missing_rows_removed
)

if total_rows > 0:

    print(
        "Benign percentage:",
        round(benign_rows / total_rows * 100, 2), "%"
    )

    print(
        "Attack percentage:",
        round(attack_rows / total_rows * 100, 2), "%"
    )

print("\nFeature count:", len(reference_features))
print("Total output columns:", len(reference_features) + 3)

print("\nSaved combined dataset:", OUTPUT_FILE)
print("Saved label summary:", SUMMARY_FILE)

print("\nOriginal label distribution:")
print(summary.to_string(index=False))

print("\nCLASS MAPPING:")
print("0 = BENIGN")
print("1 = ATTACK")

print("\nAdditional columns:")
print("Original_Label = Original traffic category")
print("Source_File = Original CSV filename")

print("=" * 70)
