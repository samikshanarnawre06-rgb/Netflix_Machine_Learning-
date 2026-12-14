
import pandas as pd
import os


def clean_data():

    # Dataset path
    input_path = "data/netflix_titles.csv"

    # Load dataset
    df = pd.read_csv(input_path)

    print("Original Dataset Shape:", df.shape)

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Remove rows where target column is missing
    df = df.dropna(subset=["type"])

    # Keep only Movie and TV Show records
    df = df[df["type"].isin(["Movie", "TV Show"])]

    # Convert release_year into numeric format
    df["release_year"] = pd.to_numeric(
        df["release_year"], errors="coerce"
    )

    # Fill missing values in categorical columns
    categorical_columns = [
        "country", "rating", "duration", "listed_in"
    ]

    for column in categorical_columns:
        df[column] = df[column].fillna("Unknown")

    # Fill missing release years with median
    df["release_year"] = df["release_year"].fillna(
        df["release_year"].median()
    )

    # Create output folder if it doesn't exist
    os.makedirs("data", exist_ok=True)

    # Save cleaned dataset
    df.to_csv("outputs/netflix.csv", index=False)

    print("Cleaned Dataset Shape:", df.shape)
    print("Data Cleaning Completed!")
    print("Cleaned file saved at: outputs/netflix.csv")


if __name__ == "__main__":
    clean_data()
