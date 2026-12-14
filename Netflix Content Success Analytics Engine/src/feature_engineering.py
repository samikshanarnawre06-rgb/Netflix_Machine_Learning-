
import pandas as pd
import numpy as np
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "output" / "netflix_cleaned.csv"
OUTPUT_PATH = BASE_DIR / "output" / "netflix_features.csv"

# Load cleaned dataset
if not INPUT_PATH.exists():
    raise FileNotFoundError(
        "Cleaned dataset not found. Run data_preprocessing.py first."
    )

df = pd.read_csv(INPUT_PATH)

# Standardize column names
df.columns = (
    df.columns.astype(str)
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

print("Original Dataset Shape:", df.shape)

# Feature 1: Content type encoding
if "type" in df.columns:
    df["type"] = df["type"].fillna("Unknown")
    df["is_movie"] = (df["type"].str.lower() == "movie").astype(int)
    df["is_tv_show"] = (df["type"].str.lower() == "tv show").astype(int)

# Feature 2: Release year features
if "release_year" in df.columns:
    df["release_year"] = pd.to_numeric(
        df["release_year"], errors="coerce"
    )

    df["content_age"] = 2026 - df["release_year"]

    df["release_decade"] = (
        (df["release_year"] // 10) * 10
    ).astype("Int64")

# Feature 3: Date added features
if "date_added" in df.columns:
    df["date_added"] = pd.to_datetime(
        df["date_added"], errors="coerce"
    )

    df["added_year"] = df["date_added"].dt.year
    df["added_month"] = df["date_added"].dt.month
    df["added_quarter"] = df["date_added"].dt.quarter

# Feature 4: Duration features
if "duration" in df.columns:
    duration = df["duration"].astype(str)

    df["duration_value"] = pd.to_numeric(
        duration.str.extract(r"(\d+)")[0],
        errors="coerce"
    )

    df["duration_unit"] = duration.str.extract(
        r"(min|season)", expand=False
    ).fillna("Unknown")

# Feature 5: Genre features
if "listed_in" in df.columns:
    df["listed_in"] = df["listed_in"].fillna("Unknown")

    df["genre_count"] = df["listed_in"].str.count(",") + 1

    df["first_genre"] = (
        df["listed_in"].str.split(",").str[0].str.strip()
    )

# Feature 6: Country features
if "country" in df.columns:
    df["country"] = df["country"].fillna("Unknown")

    df["country_count"] = df["country"].str.count(",") + 1

    df["primary_country"] = (
        df["country"].str.split(",").str[0].str.strip()
    )

# Feature 7: Description length
if "description" in df.columns:
    df["description"] = df["description"].fillna("")

    df["description_length"] = df["description"].str.len()

    df["description_word_count"] = (
        df["description"].str.split().str.len()
    )

# Feature 8: Missing information count
df["missing_information_count"] = df.isna().sum(axis=1)

# Save feature-engineered dataset
OUTPUT_PATH.parent.mkdir(exist_ok=True)

df.to_csv(OUTPUT_PATH, index=False)

print("\n========== FEATURE ENGINEERING COMPLETED ==========")
print("New Dataset Shape:", df.shape)
print("\nNew Features:")
print(df.columns.tolist())
print("\nSaved File:", OUTPUT_PATH)
