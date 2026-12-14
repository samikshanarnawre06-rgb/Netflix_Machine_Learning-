
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "output" / "netflix_features.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Load feature-engineered dataset
df = pd.read_csv(INPUT_PATH)

# Check target column
if "type" not in df.columns:
    raise ValueError("The dataset must contain a 'type' column.")

# Remove rows with missing target
df = df.dropna(subset=["type"])

# Target variable
y = df["type"].str.strip().str.lower().map({
    "movie": 0,
    "tv show": 1
})

# Keep only valid target values
valid_rows = y.notna()
df = df.loc[valid_rows].copy()
y = y.loc[valid_rows].astype(int)

# Select numeric features only
numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

# Remove target leakage and identifiers
excluded_columns = [
    "is_movie",
    "is_tv_show",
    "show_id",
    "release_year",
    "content_age"
]

features = [
    col for col in numeric_columns
    if col not in excluded_columns
]

if not features:
    raise ValueError("No usable numeric features found.")

X = df[features].replace([np.inf, -np.inf], np.nan)

# Remove features with no values
X = X.dropna(axis=1, how="all")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Models
models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeClassifier(random_state=42))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "Gradient Boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", GradientBoostingClassifier(random_state=42))
    ])
}

# Train and evaluate models
results = []

for name, model in models.items():
    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1 Score": f1_score(y_test, predictions, zero_division=0)
    })

    joblib.dump(
        model,
        MODEL_DIR / f"{name.lower().replace(' ', '_')}.pkl"
    )

# Save model comparison
results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

print("\n========== MODEL TRAINING COMPLETED ==========")
print(results_df.to_string(index=False))
print("\nModels saved in:", MODEL_DIR)
