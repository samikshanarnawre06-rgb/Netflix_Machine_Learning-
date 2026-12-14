
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def evaluate_models():

    # Step 1: Load the cleaned dataset
    df = pd.read_csv("outputs/netflix.csv")

    # Step 2: Select input features and target
    X = df[
        ["release_year", "rating", "duration", "listed_in"]
    ].copy()

    y = df["type"]

    # Step 3: Convert duration into numeric values
    X["duration"] = (
        X["duration"]
        .astype("string")
        .str.extract(r"(\d+)", expand=False)
    )

    X["duration"] = pd.to_numeric(
        X["duration"],
        errors="coerce"
    )

    # Step 4: Handle missing categorical values
    X["rating"] = X["rating"].fillna("Unknown")
    X["listed_in"] = X["listed_in"].fillna("Unknown")

    # Step 5: Create the same train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Step 6: Load the trained models
    lr_model = joblib.load("models/logistic_model.pkl")
    rf_model = joblib.load("models/random_forest_model.pkl")

    # Step 7: Make predictions
    lr_predictions = lr_model.predict(X_test)
    rf_predictions = rf_model.predict(X_test)

    # Step 8: Evaluate both models
    models = {
        "Logistic Regression": lr_predictions,
        "Random Forest": rf_predictions
    }

    results = []

    for model_name, predictions in models.items():

        print("\n" + "=" * 50)
        print(model_name)
        print("=" * 50)

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        )

        print("Accuracy :", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall   :", round(recall, 4))
        print("F1-score :", round(f1, 4))

        # Classification report
        print("\nClassification Report:")
        print(classification_report(
            y_test,
            predictions,
            zero_division=0
        ))

        # Confusion matrix
        cm = confusion_matrix(
            y_test,
            predictions,
            labels=["Movie", "TV Show"]
        )

        cm_df = pd.DataFrame(
            cm,
            index=["Actual Movie", "Actual TV Show"],
            columns=["Predicted Movie", "Predicted TV Show"]
        )

        print("Confusion Matrix:")
        print(cm_df)

        # Store results for comparison
        results.append({
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1
        })

    # Step 9: Compare model performance
    results_df = pd.DataFrame(results)

    print("\n" + "=" * 50)
    print("MODEL PERFORMANCE COMPARISON")
    print("=" * 50)

    print(results_df.round(4).to_string(index=False))

    # Step 10: Save evaluation results
    results_df.to_csv(
        "outputs/model_evaluation.csv",
        index=False
    )

    print("\nEvaluation results saved successfully!")
    print("File: outputs/model_evaluation.csv")


if __name__ == "__main__":
    evaluate_models()
