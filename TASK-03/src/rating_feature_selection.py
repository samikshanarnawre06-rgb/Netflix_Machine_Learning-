
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("outputs/rating_cleaned.csv")

# Select input features
X = df[
    [
        "type",
        "release_year",
        "duration",
        "country",
        "listed_in"
    ]
]

# Select target column
y = df["rating"]

print("Input Features (X):")
print(X.head())

print("\nTarget Variable (y):")
print(y.head())

print("\nInput Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nUnique Rating Categories:")
print(y.unique())
