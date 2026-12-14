
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Load cleaned dataset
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

# Separate categorical and numerical columns
categorical_features = ["type", "country", "listed_in"]
numerical_features = ["release_year", "duration"]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            SimpleImputer(strategy="median"),
            numerical_features
        ),
        (
            "cat",
            Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        )
    ]
)

# Create training pipeline
dt_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

rf_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# Train models
dt_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)

print("\nDecision Tree Training Completed!")
print("Random Forest Training Completed!")

# Create models folder
os.makedirs("models", exist_ok=True)

# Save models
joblib.dump(dt_model, "models/decision_tree_model.pkl")
joblib.dump(rf_model, "models/random_forest_model.pkl")

print("\nModels Saved Successfully!")
