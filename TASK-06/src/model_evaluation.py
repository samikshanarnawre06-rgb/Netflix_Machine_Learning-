
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "output" / "model_comparison.csv"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

# Check input file
if not INPUT_PATH.exists():
    raise FileNotFoundError(
        "Model comparison file not found. "
        "Run model_training.py first."
    )

# Load model results
results = pd.read_csv(INPUT_PATH)

# Check required columns
required_columns = [
    "Model", "Accuracy", "Precision", "Recall", "F1 Score"
]

for col in required_columns:
    if col not in results.columns:
        raise ValueError(f"Missing column: {col}")

# Sort models by F1 Score
results = results.sort_values(
    by="F1 Score",
    ascending=False
).reset_index(drop=True)

# Add model ranking
results["Rank"] = results.index + 1

# Save ranked results
results.to_csv(
    OUTPUT_DIR / "ranked_model_comparison.csv",
    index=False
)

print("\n========== MODEL PERFORMANCE ==========")
print(results.to_string(index=False))

# Identify best model
best_model = results.iloc[0]

print("\n========== BEST MODEL ==========")
print("Model:", best_model["Model"])
print("Accuracy:", round(best_model["Accuracy"], 4))
print("Precision:", round(best_model["Precision"], 4))
print("Recall:", round(best_model["Recall"], 4))
print("F1 Score:", round(best_model["F1 Score"], 4))

# Visualize model performance
metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

plt.figure(figsize=(12, 6))

results.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(12, 6),
    ylim=(0, 1),
    rot=15
)

plt.title("Netflix ML Model Performance Comparison")
plt.ylabel("Score")
plt.xlabel("Machine Learning Models")
plt.legend(loc="lower right")
plt.tight_layout()

# Save performance chart
chart_path = OUTPUT_DIR / "model_performance.png"

plt.savefig(chart_path, dpi=300)
plt.show()

print("\nPerformance chart saved:", chart_path)

# Create automated model evaluation summary
summary = f"""
NETFLIX MODEL EVALUATION REPORT

Total models evaluated: {len(results)}

Best performing model: {best_model['Model']}

Accuracy: {best_model['Accuracy']:.4f}
Precision: {best_model['Precision']:.4f}
Recall: {best_model['Recall']:.4f}
F1 Score: {best_model['F1 Score']:.4f}

Model ranking is based on F1 Score.
"""

report_path = OUTPUT_DIR / "model_evaluation_report.txt"

with open(report_path, "w", encoding="utf-8") as file:
    file.write(summary)

print("\nEvaluation report saved:", report_path)
print("\nMODEL EVALUATION COMPLETED!")
