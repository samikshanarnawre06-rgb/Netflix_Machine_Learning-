
import pandas as pd

# Load dataset
df = pd.read_csv("data/netflix_titles.csv")

print("Original Dataset Shape:", df.shape)

# Remove rows where rating is missing
df = df.dropna(subset=["rating"]).copy()

# Remove unnecessary columns
df = df.drop(
    columns=["show_id", "title", "description"],
    errors="ignore"
)

# Remove duplicate records
df = df.drop_duplicates()

# Save cleaned dataset
df.to_csv("outputs/rating_cleaned.csv", index=False)

print("\nData Cleaning Completed!")

print("Cleaned Dataset Shape:", df.shape)

print("\nMissing Rating Values:")
print(df["rating"].isnull().sum())

print("\nRating Categories:")
print(df["rating"].value_counts())
