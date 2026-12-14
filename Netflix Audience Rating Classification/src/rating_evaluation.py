
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load dataset
df = pd.read_csv("outputs/rating_cleaned.csv")

# Select features and target
X = df[
    ["type", "release_year", "duration", "country", "listed_in"]
].copy()

y = df["rating"].copy()

# Convert duration into numeric values
X["duration"] = X["duration"].astype("string").str.extract(
    r"(\d+)", expand=False
)
X["duration"] = pd.to_numeric(X["duration"], errors="coerce")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load tuned models
dt_model = joblib.load("models/decision_tree_model.pkl")
rf_model = joblib.load("models/random_forest_model.pkl")

models = {
    "Decision Tree": dt_model,
    "Random Forest": rf_model
}

results = []

# Evaluate each model
for name, model in models.items():

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, average="macro", zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, average="macro", zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, average="macro", zero_division=0
    )

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred, zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })

# Compare models
comparison = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(comparison)

# Save comparison
os.makedirs("outputs", exist_ok=True)

comparison.to_csv(
    "outputs/rating_model_comparison.csv",
    index=False
)

print("\nModel comparison saved successfully!")
