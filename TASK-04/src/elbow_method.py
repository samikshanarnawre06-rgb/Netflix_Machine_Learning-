
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "output" / "netflix_features.csv"

# Load feature engineered dataset
df = pd.read_csv(INPUT_PATH)

print("Original Shape:", df.shape)

# Select numerical features
X = df.select_dtypes(include=['number'])

# Apply StandardScaler
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Convert scaled data into DataFrame
X_scaled_df = pd.DataFrame(
    X_scaled,
    columns=X.columns,
    index=X.index
)

# Save scaled dataset
OUTPUT_PATH = BASE_DIR / "output" / "netflix_scaled.csv"

X_scaled_df.to_csv(OUTPUT_PATH, index=False)

print("\nData Scaling Completed!")

print("\nScaled Dataset:")
print(X_scaled_df.head())

print("\nScaled Dataset Shape:", X_scaled_df.shape)

print("\nSaved File:", OUTPUT_PATH)
