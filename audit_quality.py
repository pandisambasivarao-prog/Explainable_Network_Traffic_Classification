
from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("data")
CHUNK_SIZE = 50000

print("=" * 70)
print("CIC-IDS2017 DATA QUALITY AUDIT")
print("=" * 70)

for file in sorted(DATA_DIR.glob("*.csv")):
    print(f"\nFILE: {file.name}")

    total_rows = 0
    missing_labels = 0
    rows_with_missing_features = 0
    infinite_values = 0
    duplicate_rows = 0
    label_counts = {}

    for chunk in pd.read_csv(file, chunksize=CHUNK_SIZE, low_memory=False):
        total_rows += len(chunk)

        # Clean column names
        chunk.columns = chunk.columns.str.strip()

        if "Label" not in chunk.columns:
            print("ERROR: Label column not found")
            break

        labels = chunk["Label"].astype("string").str.strip()
        missing_labels += labels.isna().sum()

        label_counts.update({})
        for label, count in labels.value_counts(dropna=False).items():
            label_counts[label] = label_counts.get(label, 0) + count

        features = chunk.drop(columns=["Label"])

        numeric = features.apply(pd.to_numeric, errors="coerce")

        rows_with_missing_features += numeric.isna().any(axis=1).sum()
        infinite_values += np.isinf(
            numeric.to_numpy(dtype=float)
        ).sum()

        duplicate_rows += chunk.duplicated().sum()

    print("Total rows:", total_rows)
    print("Missing labels:", missing_labels)
    print("Rows with missing feature values:", rows_with_missing_features)
    print("Infinite feature values:", infinite_values)
    print("Duplicate rows within chunks:", duplicate_rows)

    print("Label counts:")
    for label, count in sorted(label_counts.items(), key=lambda x: str(x[0])):
        print(f"  {label}: {count}")

print("\n" + "=" * 70)
print("QUALITY AUDIT COMPLETED")
print("=" * 70)
