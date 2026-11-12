
from pathlib import Path
import pandas as pd

FILE = Path("outputs/combined_binary_dataset.csv")
CHUNK_SIZE = 100000

# Capture-day allocation
def get_split(filename):
    name = filename.lower()

    if "monday" in name or "tuesday" in name or "wednesday" in name:
        return "TRAIN"

    if "thursday" in name:
        return "VALIDATION"

    if "friday" in name:
        return "TEST"

    return "UNKNOWN"


print("=" * 70)
print("DAY-BASED DATASET SPLIT AUDIT")
print("=" * 70)

if not FILE.exists():
    raise FileNotFoundError(FILE)

results = {}
source_splits = {}

for chunk in pd.read_csv(
    FILE,
    usecols=["Source_File", "Target", "Original_Label"],
    chunksize=CHUNK_SIZE,
    low_memory=False
):

    for source, group in chunk.groupby("Source_File"):

        split = get_split(source)

        if split == "UNKNOWN":
            raise ValueError(f"Unknown source file: {source}")

        if source in source_splits and source_splits[source] != split:
            raise ValueError(f"Source split conflict: {source}")

        source_splits[source] = split

        key = (split, source)

        if key not in results:
            results[key] = {
                "rows": 0,
                "benign": 0,
                "attack": 0,
                "labels": {}
            }

        item = results[key]

        item["rows"] += len(group)
        item["benign"] += int((group["Target"] == 0).sum())
        item["attack"] += int((group["Target"] == 1).sum())

        counts = group["Original_Label"].value_counts()

        for label, count in counts.items():
            item["labels"][label] = (
                item["labels"].get(label, 0) + int(count)
            )

# Print split summary
totals = {
    "TRAIN": [0, 0, 0],
    "VALIDATION": [0, 0, 0],
    "TEST": [0, 0, 0]
}

for (split, source), item in sorted(results.items()):

    print(f"\n{split}: {source}")
    print("Total:", item["rows"])
    print("Benign:", item["benign"])
    print("Attack:", item["attack"])

    totals[split][0] += item["rows"]
    totals[split][1] += item["benign"]
    totals[split][2] += item["attack"]

    print("Original attack categories:")

    for label, count in sorted(
        item["labels"].items(),
        key=lambda x: x[1],
        reverse=True
    ):
        print(f"  {label}: {count}")

print("\n" + "=" * 70)
print("FINAL SPLIT SUMMARY")
print("=" * 70)

for split, values in totals.items():
    print(
        f"{split}: Total={values[0]}, "
        f"Benign={values[1]}, Attack={values[2]}"
    )

print("\nTotal records:", sum(v[0] for v in totals.values()))
print("Unique source files:", len(source_splits))

if (
    len(source_splits) == 8
    and all(v[0] > 0 for v in totals.values())
    and all(v[2] > 0 for v in totals.values())
    and sum(v[0] for v in totals.values()) == 2830743
):
    print("\nSPLIT AUDIT: PASSED")
else:
    print("\nSPLIT AUDIT: FAILED")

print("=" * 70)
