
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
VISUAL_DIR = os.path.join(BASE_DIR, "visualizations")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(VISUAL_DIR, exist_ok=True)

# Load test predictions
file_path = os.path.join(OUTPUT_DIR, "test_predictions.csv")

if not os.path.exists(file_path):
    raise FileNotFoundError(
        "test_predictions.csv not found. Run train_model.py first."
    )

df = pd.read_csv(file_path)

required_columns = [
    "Year", "Actual", "Linear_Regression",
    "Random_Forest", "ARIMA"
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns in test_predictions.csv: {missing}")

df = df[required_columns].copy()
df = df.dropna()

if df.empty:
    raise ValueError("No valid test prediction rows available.")

# Calculate evaluation metrics
models = [
    "Linear_Regression",
    "Random_Forest",
    "ARIMA"
]

results = []

for model in models:

    actual = df["Actual"]
    predicted = df[model]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted) if len(df) >= 2 else np.nan

    results.append({
        "Model": model,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2_Score": round(r2, 4) if not np.isnan(r2) else np.nan
    })

# Create comparison dataframe
evaluation_df = pd.DataFrame(results)

# Identify best model based on lowest MAE
best_model = evaluation_df.loc[
    evaluation_df["MAE"].idxmin(), "Model"
]

print("\nMODEL EVALUATION RESULTS")
print(evaluation_df.to_string(index=False))

print("\nBest model based on MAE:", best_model)

# Save detailed evaluation
evaluation_path = os.path.join(
    OUTPUT_DIR, "model_evaluation_detailed.csv"
)

evaluation_df.to_csv(evaluation_path, index=False)

# Plot 1: MAE comparison
plt.figure(figsize=(9, 5))
sns.barplot(data=evaluation_df, x="Model", y="MAE")

plt.title("Model Comparison - MAE")
plt.xlabel("Models")
plt.ylabel("Mean Absolute Error")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    os.path.join(VISUAL_DIR, "model_mae_comparison.png")
)
plt.close()

# Plot 2: Actual vs Predicted
plt.figure(figsize=(11, 6))

plt.plot(
    df["Year"], df["Actual"],
    marker="o", label="Actual"
)

for model in models:
    plt.plot(
        df["Year"], df[model],
        marker="o", linestyle="--", label=model
    )

plt.title("Actual vs Predicted Netflix Releases")
plt.xlabel("Year")
plt.ylabel("Number of Releases")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    os.path.join(VISUAL_DIR, "actual_vs_predicted.png")
)
plt.close()

print("\nEvaluation completed successfully!")
print("Saved:", evaluation_path)
print("Graphs saved in:", VISUAL_DIR)
