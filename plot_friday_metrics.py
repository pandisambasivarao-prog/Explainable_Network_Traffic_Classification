import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Load Friday test results
metrics_path = Path("outputs/v2/friday_test_metrics.json")

with open(metrics_path, "r") as file:
    results = json.load(file)

output_dir = Path("outputs/v2")
output_dir.mkdir(parents=True, exist_ok=True)

# Extract performance metrics
names = ["Accuracy", "Precision", "Recall", "F1-Score"]
values = [
    results["Accuracy"] * 100,
    results["Attack_Precision"] * 100,
    results["Attack_Recall"] * 100,
    results["Attack_F1_Score"] * 100
]

print("\nFRIDAY TEST PERFORMANCE - RANDOM FOREST")
print("=" * 45)

for name, value in zip(names, values):
    print(f"{name:<15}: {value:.2f}%")

# Graph 1: Performance metrics
plt.figure(figsize=(10, 6))

bars = plt.bar(names, values)

plt.title("Random Forest - Friday Test Performance")
plt.ylabel("Score (%)")
plt.xlabel("Evaluation Metrics")
plt.ylim(0, 110)
plt.grid(axis="y", linestyle="--", alpha=0.5)

for bar, value in zip(bars, values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 2,
        f"{value:.2f}%",
        ha="center",
        fontsize=11
    )

plt.tight_layout()
plt.savefig(output_dir / "friday_test_performance_metrics.png", dpi=300)
plt.show()

# Graph 2: Confusion matrix
tn = results["True_Negative"]
fp = results["False_Positive"]
fn = results["False_Negative"]
tp = results["True_Positive"]

matrix = np.array([[tn, fp], [fn, tp]])

plt.figure(figsize=(7, 6))
plt.imshow(matrix)

plt.title("Random Forest - Friday Test Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.xticks([0, 1], ["BENIGN", "ATTACK"])
plt.yticks([0, 1], ["BENIGN", "ATTACK"])
plt.colorbar(label="Number of Flows")

for i in range(2):
    for j in range(2):
        plt.text(j, i, f"{matrix[i, j]:,}", ha="center",
                 va="center", fontsize=12)

plt.tight_layout()
plt.savefig(output_dir / "friday_test_confusion_matrix.png", dpi=300)
plt.show()

print("\nGraphs saved successfully:")
print(output_dir / "friday_test_performance_metrics.png")
print(output_dir / "friday_test_confusion_matrix.png")
