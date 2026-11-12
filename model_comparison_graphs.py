
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Read actual model comparison results
file_path = Path("outputs/v2/model_comparison.csv")
output_path = Path("outputs/v2")

df = pd.read_csv(file_path)

# Convert metrics into percentages
metrics = {
    "Accuracy": "Accuracy",
    "Attack Precision": "Attack_Precision",
    "Attack Recall": "Attack_Recall",
    "Attack F1-Score": "Attack_F1"
}

for title, column in metrics.items():
    df[column] = df[column] * 100

# Print exact comparison
print("\nMODEL COMPARISON - VALIDATION RESULTS")
print("=" * 55)

for _, row in df.iterrows():
    print(f"\nModel: {row['Model']}")
    print(f"Accuracy: {row['Accuracy']:.2f}%")
    print(f"Attack Precision: {row['Attack_Precision']:.2f}%")
    print(f"Attack Recall: {row['Attack_Recall']:.2f}%")
    print(f"Attack F1-Score: {row['Attack_F1']:.2f}%")
    print(f"Training Time: {row['Training_Time_Seconds']:.2f} seconds")

# Graph 1: Four performance metrics
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

for ax, (title, column) in zip(axes.flatten(), metrics.items()):
    bars = ax.bar(df["Model"], df[column])
    ax.set_title(title)
    ax.set_ylabel("Score (%)")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)

    for bar in bars:
        value = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1,
            f"{value:.2f}%",
            ha="center"
        )

fig.suptitle("Model Performance Comparison - Validation Dataset")
plt.tight_layout()
plt.savefig(output_path / "model_performance_comparison.png", dpi=300)
plt.show()

# Graph 2: Training time
plt.figure(figsize=(9, 5))
bars = plt.bar(df["Model"], df["Training_Time_Seconds"])
plt.title("Model Training Time Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Training Time (Seconds)")
plt.grid(axis="y", alpha=0.3)

for bar in bars:
    value = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.2,
        f"{value:.2f}s",
        ha="center"
    )

plt.tight_layout()
plt.savefig(output_path / "model_training_time_comparison.png", dpi=300)
plt.show()

print("\nGraphs saved successfully:")
print(output_path / "model_performance_comparison.png")
print(output_path / "model_training_time_comparison.png")
