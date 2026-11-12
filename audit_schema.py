
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data")
files = sorted(DATA_DIR.glob("*.csv"))

reference_features = None

print("=" * 70)
print("CIC-IDS2017 FEATURE SCHEMA AUDIT")
print("=" * 70)

for file in files:
    print("\nFILE:", file.name)

    try:
        header = pd.read_csv(
            file,
            nrows=0,
            encoding_errors="replace"
        )

        header.columns = header.columns.str.strip()

        if "Label" not in header.columns:
            print("ERROR: Label column missing")
            continue

        features = [
            col for col in header.columns
            if col != "Label"
        ]

        print("Total columns:", len(header.columns))
        print("Feature columns:", len(features))

        if reference_features is None:
            reference_features = set(features)
            print("Reference schema established.")

        else:
            missing = reference_features - set(features)
            extra = set(features) - reference_features

            print("Missing features:", sorted(missing))
            print("Extra features:", sorted(extra))

            if not missing and not extra:
                print("SCHEMA: COMPATIBLE")
            else:
                print("SCHEMA: DIFFERENT")

        if len(header.columns) != len(set(header.columns)):
            print("WARNING: Duplicate column names found.")

    except Exception as e:
        print("ERROR:", e)

print("\n" + "=" * 70)
print("SCHEMA AUDIT COMPLETED")
print("=" * 70)
