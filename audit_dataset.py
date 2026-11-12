
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data")

csv_files = list(DATA_DIR.glob("*.csv"))

print("=" * 65)
print("CIC-IDS2017 DATASET AUDIT")
print("=" * 65)

print(f"\nTotal CSV files found: {len(csv_files)}")

for file in csv_files:
    print("\n" + "-" * 65)
    print("FILE:", file.name)
    print("SIZE (MB):", round(file.stat().st_size / (1024 * 1024), 2))

    try:
        # Read only the header first
        header = pd.read_csv(file, nrows=0)
        label_col = next(
            (c for c in header.columns if c.strip().lower() == "label"),
            None
        )

        if label_col is None:
            print("ERROR: Label column not found")
            continue

        # Read only the Label column
        labels = pd.read_csv(
            file,
            usecols=[label_col],
            low_memory=False
        )

        labels[label_col] = (
            labels[label_col].astype(str).str.strip().str.upper()
        )

        print("TOTAL RECORDS:", len(labels))
        print("\nLABEL DISTRIBUTION:")
        print(labels[label_col].value_counts().to_string())

    except Exception as e:
        print("ERROR:", e)

print("\n" + "=" * 65)
print("DATASET AUDIT COMPLETED")
print("=" * 65)
