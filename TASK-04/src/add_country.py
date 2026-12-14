
import pandas as pd

# Load original Netflix dataset
original = pd.read_csv("Data/netflix_titles.csv")

# Load feature dataset
features = pd.read_csv("output/netflix_features.csv")

# Check whether show_id is available
if "show_id" not in original.columns or "show_id" not in features.columns:
    raise ValueError("show_id column is missing from one of the datasets.")

# Select country information
country_data = original[["show_id", "country"]]

# Remove old country column if present
features = features.drop(columns=["country"], errors="ignore")

# Merge country column using show_id
features = features.merge(
    country_data,
    on="show_id",
    how="left"
)

# Save updated dataset
features.to_csv(
    "output/netflix_features.csv",
    index=False
)

print("Country column added successfully!")
print(features[["show_id", "country"]].head())

print("\nMissing country values:")
print(features["country"].isnull().sum())
