
import joblib

saved = joblib.load("models/random_forest.joblib")

model = saved["model"]
features = saved["features"]

print("Model type:", type(model))
print("Number of features:", len(features))
print("Pipeline steps:", model.named_steps.keys())
print("Classes:", model.classes_)
print("First 10 features:", features[:10])
