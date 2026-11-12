
from pathlib import Path
import numpy as np
import pandas as pd

# =====================================================
# SETTINGS
# =====================================================

INPUT_FILE = Path("outputs/combined_binary_dataset.csv")
OUTPUT_FILE = Path("outputs/train_sample_v2.csv")

SAMPLE_PER_CLASS = 100000
CHUNK_SIZE = 50000
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)

# =====================================================
# CHECK INPUT
# =====================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

print("=" * 65)
print("CREATING TRAINING SAMPLE V2")
print("=" * 65)

# Read column names
columns = pd.read_csv(INPUT_FILE, nrows=0).columns.tolist()

metadata = ["Target", "Original_Label", "Source_File"]
features = [c for c in columns if c not in metadata]

if len(features) != 78:
    raise ValueError(
        f"Expected 78 features, found {len(features)}"
    )

# Separate random reservoirs for each class
reservoirs = {
    0: pd.DataFrame(),
    1: pd.DataFrame()
}

processed_train_rows = 0

# =====================================================
# STREAM DATA AND SAMPLE TRAINING ROWS
# =====================================================

for chunk_number, chunk in enumerate(
    pd.read_csv(
        INPUT_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ),
    start=1
):

    # Keep only Monday, Tuesday and Wednesday
    train_mask = chunk["Source_File"].str.contains(
        r"Monday|Tuesday|Wednesday",
        case=False,
        regex=True,
        na=False
    )

    train_chunk = chunk.loc[train_mask].copy()

    if train_chunk.empty:
        continue

    processed_train_rows += len(train_chunk)

    # Ensure binary target values
    train_chunk["Target"] = pd.to_numeric(
        train_chunk["Target"],
        errors="coerce"
    )

    train_chunk = train_chunk[
        train_chunk["Target"].isin([0, 1])
    ].copy()

    # Convert features to numeric and handle infinity
    train_chunk[features] = train_chunk[features].apply(
        pd.to_numeric,
        errors="coerce"
    )

    train_chunk[features] = train_chunk[features].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Random-reservoir sampling for each class
    for class_value in [0, 1]:

        class_chunk = train_chunk[
            train_chunk["Target"] == class_value
        ].copy()

        if class_chunk.empty:
            continue

        class_chunk["_random_key"] = rng.random(
            len(class_chunk)
        )

        combined = pd.concat(
            [reservoirs[class_value], class_chunk],
            ignore_index=True
        )

        reservoirs[class_value] = (
            combined
            .nsmallest(SAMPLE_PER_CLASS, "_random_key")
            .reset_index(drop=True)
        )

    if chunk_number % 5 == 0:
        print(
            f"Chunks processed: {chunk_number} | "
            f"Training rows scanned: {processed_train_rows:,} | "
            f"Benign sample: {len(reservoirs[0]):,} | "
            f"Attack sample: {len(reservoirs[1]):,}"
        )

# =====================================================
# FINALIZE SAMPLE
# =====================================================

if (
    len(reservoirs[0]) != SAMPLE_PER_CLASS
    or len(reservoirs[1]) != SAMPLE_PER_CLASS
):
    raise ValueError(
        "Required sample size was not reached. "
        "Check the dataset and source filenames."
    )

sample = pd.concat(
    [reservoirs[0], reservoirs[1]],
    ignore_index=True
)

sample = sample.drop(columns=["_random_key"])

sample = sample.sample(
    frac=1,
    random_state=RANDOM_SEED
).reset_index(drop=True)

# Save without changing the original combined dataset
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

sample.to_csv(OUTPUT_FILE, index=False)

# =====================================================
# VERIFICATION
# =====================================================

print("\n" + "=" * 65)
print("TRAINING SAMPLE VERIFICATION")
print("=" * 65)

print("Training rows scanned:", f"{processed_train_rows:,}")
print("Sample records:", f"{len(sample):,}")
print("Feature count:", len(features))
print("\nTarget distribution:")
print(sample["Target"].value_counts().sort_index())

print("\nOriginal attack categories:")
print(
    sample.loc[sample["Target"] == 1, "Original_Label"]
    .value_counts()
)

print("\nSource files:")
print(sample["Source_File"].value_counts())

print("\nMissing feature values:", int(
    sample[features].isna().any(axis=1).sum()
))

print("\nSaved:", OUTPUT_FILE)

if (
    len(sample) == 200000
    and (sample["Target"] == 0).sum() == 100000
    and (sample["Target"] == 1).sum() == 100000
    and sample["Source_File"].str.contains(
        r"Monday|Tuesday|Wednesday",
        case=False,
        regex=True
    ).all()
):
    print("\nTRAINING SAMPLE STATUS: PASSED")
else:
    print("\nTRAINING SAMPLE STATUS: FAILED")

print("=" * 65)
