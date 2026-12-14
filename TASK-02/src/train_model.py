
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def train_models():

    # Step 1: Load the cleaned dataset
    df = pd.read_csv("outputs/netflix.csv")

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    # Step 2: Separate input features and target
    X = df[
        ["release_year", "rating", "duration", "listed_in"]
    ].copy()

    y = df["type"]

    # Step 3: Convert duration into numeric values
    # Example: "115 min" becomes 115
    # Example: "2 Seasons" becomes 2
    X["duration"] = (
        X["duration"]
        .astype("string")
        .str.extract(r"(\d+)", expand=False)
    )

    X["duration"] = pd.to_numeric(
        X["duration"],
        errors="coerce"
    )

    # Step 4: Handle missing values
    X["rating"] = X["rating"].fillna("Unknown")
    X["listed_in"] = X["listed_in"].fillna("Unknown")

    print("\nFeatures selected successfully!")
    print("Input features:", X.columns.tolist())

    # Step 5: Separate numerical and categorical columns
    numerical_columns = ["release_year", "duration"]

    categorical_columns = ["rating", "listed_in"]

    # Step 6: Create preprocessing pipelines
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Step 7: Combine preprocessing steps
    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, numerical_columns),
        ("cat", categorical_pipeline, categorical_columns)
    ])

    # Step 8: Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining data:", X_train.shape)
    print("Testing data:", X_test.shape)

    # Step 9: Create Logistic Regression model
    lr_model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Train Logistic Regression
    print("\nTraining Logistic Regression...")
    lr_model.fit(X_train, y_train)

    # Predict using Logistic Regression
    lr_predictions = lr_model.predict(X_test)

    # Calculate accuracy
    lr_accuracy = accuracy_score(y_test, lr_predictions)

    print("Logistic Regression Accuracy:", round(lr_accuracy, 4))

    # Step 10: Create Random Forest model
    rf_model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ))
    ])

    # Train Random Forest
    print("\nTraining Random Forest...")
    rf_model.fit(X_train, y_train)

    # Predict using Random Forest
    rf_predictions = rf_model.predict(X_test)

    # Calculate accuracy
    rf_accuracy = accuracy_score(y_test, rf_predictions)

    print("Random Forest Accuracy:", round(rf_accuracy, 4))

    # Step 11: Compare model performance
    print("\nModel Comparison")

    if lr_accuracy > rf_accuracy:
        print("Logistic Regression performs better.")
        best_model = lr_model
        best_model_name = "Logistic Regression"

    elif rf_accuracy > lr_accuracy:
        print("Random Forest performs better.")
        best_model = rf_model
        best_model_name = "Random Forest"

    else:
        print("Both models have the same accuracy.")
        best_model = rf_model
        best_model_name = "Random Forest"

    # Step 12: Create models folder if it doesn't exist
    os.makedirs("models", exist_ok=True)

    # Step 13: Save trained models
    joblib.dump(lr_model, "models/logistic_model.pkl")
    joblib.dump(rf_model, "models/random_forest_model.pkl")

    joblib.dump(best_model, "models/best_model.pkl")

    # Step 14: Display final results
    print("\nBest Model:", best_model_name)
    print("Model Training Completed Successfully!")

    print("\nSaved models:")
    print("models/logistic_model.pkl")
    print("models/random_forest_model.pkl")
    print("models/best_model.pkl")


if __name__ == "__main__":
    train_models()
