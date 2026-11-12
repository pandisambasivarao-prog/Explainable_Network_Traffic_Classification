
from pathlib import Path
import pandas as pd

FILE = Path("outputs/combined_binary_dataset.csv")
CHUNK_SIZE = 100000

print("=" * 65)
print("COMBINED DATASET VERIFICATION")
print("=" * 65)

if not FILE.exists():
    raise FileNotFoundError(FILE)

# Check column structure
columns = pd.read_csv(FILE, nrows=0).columns.tolist()

print("\nTotal columns:", len(columns))
print("Feature columns:", len(columns) - 3)

required = ["Original_Label", "Target", "Source_File"]

for col in required:
    if col not in columns:
        raise ValueError(f"Missing column: {col}")

features = [
    c for c in columns
    if c not in required
]

if len(features) != 78:
    raise ValueError("Expected exactly 78 feature columns")

# Verify records in chunks
total = 0
target_counts = {0: 0, 1: 0}
source_counts = {}
label_counts = {}
invalid_targets = 0
mapping_errors = 0
missing_sources = 0

for chunk in pd.read_csv(
    FILE,
    usecols=required,
    chunksize=CHUNK_SIZE,
    low_memory=False
):

    total += len(chunk)

    targets = pd.to_numeric(
        chunk["Target"], errors="coerce"
    )

    for value, count in targets.value_counts().items():
        if value in target_counts:
            target_counts[int(value)] += int(count)
        else:
            invalid_targets += int(count)

    expected = (
        chunk["Original_Label"]
        .astype("string")
        .str.strip()
        .str.upper()
        .ne("BENIGN")
        .astype("int8")
    )

    mapping_errors += int(
        (targets.notna() & (targets != expected)).sum()
    )

    missing_sources += int(
        chunk["Source_File"].isna().sum()
    )

    for name, count in chunk["Source_File"].value_counts().items():
        source_counts[name] = (
            source_counts.get(name, 0) + int(count)
        )

    for name, count in chunk["Original_Label"].value_counts().items():
        label_counts[name] = (
            label_counts.get(name, 0) + int(count)
        )

print("\nTOTAL RECORDS:", total)
print("BENIGN (0):", target_counts[0])
print("ATTACK (1):", target_counts[1])

print("\nINVALID TARGET RECORDS:", invalid_targets)
print("LABEL MAPPING ERRORS:", mapping_errors)
print("MISSING SOURCE FILENAMES:", missing_sources)

print("\nRECORDS BY SOURCE FILE:")
for name, count in sorted(source_counts.items()):
    print(name, ":", count)

print("\nORIGINAL LABEL COUNT:")
for name, count in sorted(
    label_counts.items(),
    key=lambda x: x[1],
    reverse=True
):
    print(name, ":", count)

print("\nVERIFICATION STATUS:")

if (
    len(columns) == 81
    and total == 2830743
    and target_counts[0] == 2273097
    and target_counts[1] == 557646
    and invalid_targets == 0
    and mapping_errors == 0
    and missing_sources == 0
    and len(source_counts) == 8
):
    print("PASSED")
else:
    print("FAILED - INVESTIGATE THE RESULTS")

print("=" * 65)
