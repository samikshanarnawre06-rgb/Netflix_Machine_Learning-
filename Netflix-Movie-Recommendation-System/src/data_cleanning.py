
import pandas as pd
import os

# Load dataset
df = pd.read_csv("dataset/netflix_titles.csv")

print("Original Dataset Shape:", df.shape)

# Clean column names
df.columns = df.columns.str.strip().str.lower()

# Remove duplicate records
df.drop_duplicates(inplace=True)

# Columns required for recommendations
required_columns = [
    "type",
    "title",
    "director",
    "cast",
    "country",
    "listed_in",
    "description"
]

# Add missing columns automatically
for col in required_columns:
    if col not in df.columns:
        df[col] = ""

# Handle missing values
for col in required_columns:
    df[col] = df[col].fillna("").astype(str)

# Clean text data
for col in required_columns:
    df[col] = df[col].str.strip().str.lower()

# Remove records with missing titles
df = df[df["title"] != ""]

# Create combined content features
df["content_features"] = (
    df["type"] + " " +
    df["director"] + " " +
    df["cast"] + " " +
    df["country"] + " " +
    df["listed_in"] + " " +
    df["description"]
)

# Create output folder
os.makedirs("output", exist_ok=True)

# Save cleaned dataset
df.to_csv("output/netflix_cleaned.csv", index=False)

print("\nData Cleaning Completed!")
print("Cleaned Dataset Shape:", df.shape)
print("Saved: output/netflix_cleaned.csv")

print("\nFirst 5 Records:")
print(df[["title", "content_features"]].head())

print("\nAvailable Columns:")
print(df.columns.tolist())
