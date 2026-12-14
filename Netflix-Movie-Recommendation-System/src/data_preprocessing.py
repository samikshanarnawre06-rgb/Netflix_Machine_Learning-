
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/netflix_titles.csv")

# Display first five rows
print("\nFirst Five Records:")
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column information
print("\nDataset Information:")
print(df.info())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Dataset columns
print("\nColumn Names:")
print(df.columns.tolist())
