
import pandas as pd

# Load Netflix dataset
df = pd.read_csv("data/netflix_titles.csv")

# Dataset information
print("Dataset Shape:", df.shape)

print("\nDataset Columns:")
print(df.columns.tolist())

# Check rating categories
print("\nRating Categories:")
print(df["rating"].value_counts())

# Check missing values
print("\nMissing Values:")
print(df["rating"].isnull().sum())

# Percentage of each rating
print("\nRating Percentage:")
print(
    df["rating"].value_counts(normalize=True) * 100
)
