
from pathlib import Path
import joblib

model_path = Path("models/random_forest.joblib")
saved_data = joblib.load(model_path)

print("Saved object type:", type(saved_data))

if isinstance(saved_data, dict):
    print("\nDictionary keys:")
    for key, value in saved_data.items():
        print(f"Key: {key!r} | Type: {type(value)}")

        if hasattr(value, "n_features_in_"):
            print("  Expected features:", value.n_features_in_)

        if hasattr(value, "feature_names_in_"):
            print("  Feature names:", value.feature_names_in_)

        if isinstance(value, (list, tuple)):
            print("  List/tuple length:", len(value))
            print("  First items:", value[:5])
else:
    print("The saved object is not a dictionary.")
