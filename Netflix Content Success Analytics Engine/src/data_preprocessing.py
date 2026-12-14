
import pandas as pd
from pathlib import Path

# Project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Find dataset
possible_paths = [
    BASE_DIR / "dataset" / "netflix_titles.csv",
    BASE_DIR / "data" / "netflix_titles.csv",
    BASE_DIR / "netflix_titles.csv"
]

DATA_PATH = next(
    (path for path in possible_paths if path.exists()),
    None
)

if DATA_PATH is None:
    raise FileNotFoundError(
        "Netflix dataset not found. Check your dataset folder."
    )

# Load dataset
df = pd.read_csv(DATA_PATH)

# Clean column names
df.columns = (
    df.columns.astype(str)
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

print("\n========== DATASET OVERVIEW ==========")
print("Dataset:", DATA_PATH)
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

# Remove duplicate records
df = df.drop_duplicates()

# Clean text columns
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# Handle missing values in existing columns only
missing_values = {
    "director": "Unknown",
    "cast": "Unknown",
    "country": "Unknown",
    "rating": "Unknown",
    "duration": "Unknown",
    "listed_in": "Unknown",
    "description": "No description"
}

for col, value in missing_values.items():
    if col in df.columns:
        df[col] = df[col].fillna(value)

# Convert date_added if it exists
if "date_added" in df.columns:
    df["date_added"] = pd.to_datetime(
        df["date_added"],
        format="mixed",
        errors="coerce"
    )

# Create output folder
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Save cleaned dataset
OUTPUT_PATH = OUTPUT_DIR / "netflix_cleaned.csv"

df.to_csv(OUTPUT_PATH, index=False)

print("\n========== PREPROCESSING COMPLETED ==========")
print("Cleaned Dataset Shape:", df.shape)
print("Saved File:", OUTPUT_PATH)
