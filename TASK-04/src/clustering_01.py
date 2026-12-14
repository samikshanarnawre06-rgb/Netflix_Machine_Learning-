import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/netflix_titles.csv")

# Display first five rows
print(df.head())

# Check dataset shape
print("Dataset Shape:", df.shape)

# Check column names
print(df.columns)

# Check missing values
print(df.isnull().sum())

# Check data types
print(df.info())


# Dataset information

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe(include="all"))