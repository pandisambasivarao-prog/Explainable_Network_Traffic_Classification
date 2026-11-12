
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

file_path = Path("outputs/v2/friday_test_category_results.csv")
output_path = Path("outputs/v2")

df = pd.read_csv(file_path)

# Keep attack categories only
attacks = df[df["Original_Label"] != "BENIGN"].copy()

attacks["Attack_Recall_Percent"] = (
    attacks["Attack_Recall"] * 100
)

print("\nFRIDAY TEST - CATEGORY-WISE ATTACK DETECTION")
print("=" * 55)

for _, row in attacks.iterrows():
    print(f"\nCategory: {row['Original_Label']}")
    print(f"Actual attacks: {row['Actual_Attacks']:,}")
    print(f"Detected: {row['Detected_Attacks']:,}")
    print(f"Missed: {row['Missed_Attacks']:,}")
    print(f"Recall: {row['Attack_Recall_Percent']:.2f}%")

# Graph 1: Category-wise recall
plt.figure(figsize=(10, 6))

bars = plt.bar(
    attacks["Original_Label"],
    attacks["Attack_Recall_Percent"]
)

plt.title("Random Forest - Attack Category Recall (Friday Test)")
plt.xlabel("Attack Category")
plt.ylabel("Recall (%)")
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)

for bar in bars:
    value = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1,
        f"{value:.2f}%",
        ha="center"
    )

plt.tight_layout()
plt.savefig(output_path / "friday_category_recall.png", dpi=300)
plt.show()

# Graph 2: Detected versus missed attacks
x = range(len(attacks))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    [i - width / 2 for i in x],
    attacks["Detected_Attacks"],
    width,
    label="Detected"
)

plt.bar(
    [i + width / 2 for i in x],
    attacks["Missed_Attacks"],
    width,
    label="Missed"
)

plt.xticks(list(x), attacks["Original_Label"])
plt.title("Detected vs Missed Attacks - Friday Test")
plt.xlabel("Attack Category")
plt.ylabel("Number of Flows")
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(output_path / "friday_detected_vs_missed.png", dpi=300)
plt.show()

print("\nGraphs saved successfully:")
print(output_path / "friday_category_recall.png")
print(output_path / "friday_detected_vs_missed.png")
