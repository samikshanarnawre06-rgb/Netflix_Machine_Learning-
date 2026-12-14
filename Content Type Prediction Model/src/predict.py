
import pandas as pd
import joblib


def predict_content():

    # Step 1: Load the best trained model
    model = joblib.load("models/best_model.pkl")

    # Step 2: Create sample Netflix data
    new_data = pd.DataFrame({
        "release_year": [2024],
        "rating": ["TV-MA"],
        "duration": ["120 min"],
        "listed_in": ["Dramas, International Movies"]
    })

    # Step 3: Convert duration into numeric value
    new_data["duration"] = (
        new_data["duration"]
        .astype("string")
        .str.extract(r"(\d+)", expand=False)
    )

    new_data["duration"] = pd.to_numeric(
        new_data["duration"],
        errors="coerce"
    )

    # Step 4: Make prediction
    prediction = model.predict(new_data)

    # Step 5: Display result
    print("\nNetflix Content Prediction")
    print("--------------------------")
    print("Release Year:", 2024)
    print("Rating: TV-MA")
    print("Duration: 120 min")
    print("Listed In: Dramas, International Movies")

    print("\nPredicted Content Type:", prediction[0])


if __name__ == "__main__":
    predict_content()
