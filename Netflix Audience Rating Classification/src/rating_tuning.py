
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("outputs/rating_cleaned.csv")

X = df[
    ["type", "release_year", "duration", "country", "listed_in"]
].copy()

y = df["rating"].copy()

# Convert duration into numbers
X["duration"] = X["duration"].astype("string").str.extract(
    r"(\d+)", expand=False
)
X["duration"] = pd.to_numeric(X["duration"], errors="coerce")

# Features
categorical_features = ["type", "country", "listed_in"]
numerical_features = ["release_year", "duration"]

# Preprocessing
preprocessor = ColumnTransformer([
    (
        "num",
        SimpleImputer(strategy="median"),
        numerical_features
    ),
    (
        "cat",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]),
        categorical_features
    )
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Decision Tree pipeline
dt_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

# Random Forest pipeline
rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    ))
])

# Hyperparameter settings
dt_params = {
    "classifier__max_depth": [10, 20, None],
    "classifier__min_samples_split": [2, 5]
}

rf_params = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [20, None],
    "classifier__min_samples_split": [2, 5]
}

# Tune Decision Tree
print("Tuning Decision Tree...")

dt_search = GridSearchCV(
    dt_pipeline,
    dt_params,
    cv=3,
    scoring="f1_macro",
    n_jobs=-1
)

dt_search.fit(X_train, y_train)

# Tune Random Forest
print("\nTuning Random Forest...")

rf_search = GridSearchCV(
    rf_pipeline,
    rf_params,
    cv=3,
    scoring="f1_macro",
    n_jobs=-1
)

rf_search.fit(X_train, y_train)

# Display results
print("\nDecision Tree Best Parameters:")
print(dt_search.best_params_)

print("Decision Tree Best CV F1:", dt_search.best_score_)

print("\nRandom Forest Best Parameters:")
print(rf_search.best_params_)

print("Random Forest Best CV F1:", rf_search.best_score_)

# Select best model using cross-validation score
if dt_search.best_score_ >= rf_search.best_score_:
    best_model = dt_search.best_estimator_
    best_name = "Decision Tree"
else:
    best_model = rf_search.best_estimator_
    best_name = "Random Forest"

# Save tuned models
os.makedirs("models", exist_ok=True)

joblib.dump(
    dt_search.best_estimator_,
    "models/decision_tree_model.pkl"
)

joblib.dump(
    rf_search.best_estimator_,
    "models/random_forest_model.pkl"
)

joblib.dump(
    best_model,
    "models/best_rating_model.pkl"
)

print("\nBest Model:", best_name)
print("Tuned models saved successfully!")
