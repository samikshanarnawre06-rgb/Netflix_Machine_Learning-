

import pandas as pd
import numpy as np
from pathlib import Path

# ==================================
# 1. PROJECT PATH
# ==================================

BASE_DIR = Path(__file__).resolve().parent.parent

# Search CSV file automatically
possible_paths = [
    BASE_DIR / "data"/"netflix_titles.csv",
    BASE_DIR / "netflix_titles.csv",
    BASE_DIR / "src" / "netflix_titles.csv"
]

DATA_PATH = None

for path in possible_paths:
    if path.exists():
        DATA_PATH = path
        break

if DATA_PATH is None:
    raise FileNotFoundError(
        "Netflix CSV not found. Please place "
        "netflix_titles.csv inside dataset folder."
    )

print("Dataset Found:", DATA_PATH)

# ==================================
# 2. LOAD DATASET
# ==================================

df = pd.read_csv(DATA_PATH)

print("\nOriginal Dataset Shape:", df.shape)

# ==================================
# 3. FEATURE SELECTION
# ==================================

features = [
    'type',
    'release_year',
    'rating',
    'duration',
    'country',
    'listed_in'
]

df = df[features].copy()

# ==================================
# 4. MISSING VALUE HANDLING
# ==================================

df['rating'] = df['rating'].fillna('Unknown')
df['country'] = df['country'].fillna('Unknown')
df['listed_in'] = df['listed_in'].fillna('Unknown')
df['duration'] = df['duration'].fillna('0 min')

df = df.dropna(subset=['release_year'])

# ==================================
# 5. FEATURE EXTRACTION
# ==================================

# Extract primary country
df['primary_country'] = (
    df['country'].str.split(',').str[0].str.strip()
)

# Extract primary genre
df['primary_genre'] = (
    df['listed_in'].str.split(',').str[0].str.strip()
)

# Extract numerical duration
df['duration_value'] = pd.to_numeric(
    df['duration'].str.extract(r'(\d+)')[0],
    errors='coerce'
).fillna(0)

# Create movie indicator
df['is_movie'] = (df['type'] == 'Movie').astype(int)

# Create duration type
df['duration_type'] = np.where(
    df['type'] == 'Movie',
    'Movie Minutes',
    'TV Seasons'
)

# ==================================
# 6. CATEGORICAL FEATURE REDUCTION
# ==================================

top_countries = (
    df['primary_country'].value_counts().head(10).index
)

top_genres = (
    df['primary_genre'].value_counts().head(10).index
)

df['primary_country'] = df['primary_country'].where(
    df['primary_country'].isin(top_countries),
    'Other'
)

df['primary_genre'] = df['primary_genre'].where(
    df['primary_genre'].isin(top_genres),
    'Other'
)

# ==================================
# 7. ONE-HOT ENCODING
# ==================================

df_encoded = pd.get_dummies(
    df,
    columns=[
        'rating',
        'primary_country',
        'primary_genre',
        'duration_type'
    ],
    dtype=int
)

# ==================================
# 8. REMOVE UNNECESSARY COLUMNS
# ==================================

df_encoded.drop(
    columns=[
        'type',
        'duration',
        'country',
        'listed_in'
    ],
    inplace=True
)

# ==================================
# 9. DATA TYPE CONVERSION
# ==================================

df_encoded['release_year'] = pd.to_numeric(
    df_encoded['release_year'],
    errors='coerce'
)

df_encoded = df_encoded.select_dtypes(
    include=['number', 'bool']
)

df_encoded = df_encoded.replace(
    [np.inf, -np.inf], np.nan
).fillna(0)

# ==================================
# 10. SAVE PROCESSED DATASET
# ==================================

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "netflix_features.csv"

df_encoded.to_csv(OUTPUT_PATH, index=False)

# ==================================
# 11. FINAL REPORT
# ==================================

print("\n========== FEATURE ENGINEERING REPORT ==========")

print("Original Dataset Shape:", pd.read_csv(DATA_PATH).shape)

print("Processed Dataset Shape:", df_encoded.shape)

print("\nFirst Five Rows:")
print(df_encoded.head())

print("\nTotal Missing Values:", df_encoded.isnull().sum().sum())

print("\nFeature Engineering Completed Successfully!")

print("\nSaved File:", OUTPUT_PATH)
