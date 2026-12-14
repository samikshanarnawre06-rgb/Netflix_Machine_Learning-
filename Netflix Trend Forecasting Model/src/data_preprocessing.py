
# =====================================================
# NETFLIX FUTURE CONTENT FORECASTING
# PHASE 1 & 2: DATA COLLECTION AND PREPROCESSING
# =====================================================

import pandas as pd
import numpy as np
import os

# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "netflix_titles.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =====================================================
# 2. LOAD DATASET
# =====================================================

print("\nLoading Netflix Dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset Loaded Successfully!")

# =====================================================
# 3. DATASET OVERVIEW
# =====================================================

print("\n========== DATASET OVERVIEW ==========")

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

# =====================================================
# 4. CHECK MISSING VALUES
# =====================================================

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())

# =====================================================
# 5. CHECK AND REMOVE DUPLICATES
# =====================================================

print("\n========== DUPLICATE CHECK ==========")

print("Duplicate Records:", df.duplicated().sum())

df = df.drop_duplicates()

# =====================================================
# 6. SELECT IMPORTANT COLUMNS
# =====================================================

required_columns = [
    "show_id",
    "type",
    "title",
    "release_year",
    "date_added"
]

df = df[required_columns].copy()

# =====================================================
# 7. HANDLE MISSING VALUES
# =====================================================

print("\n========== DATA CLEANING ==========")

df["type"] = df["type"].fillna("Unknown")

df["release_year"] = pd.to_numeric(
    df["release_year"],
    errors="coerce"
)

df = df.dropna(subset=["release_year"])

df["release_year"] = df["release_year"].astype(int)

# =====================================================
# 8. FILTER VALID RELEASE YEARS
# =====================================================

df = df[
    (df["release_year"] >= 1900) &
    (df["release_year"] <= 2026)
].copy()

# =====================================================
# 9. CREATE YEARLY RELEASE DATA
# =====================================================

print("\nCreating Yearly Release Trends...")

yearly_data = (
    df.groupby("release_year")
    .agg(
        total_releases=("show_id", "count"),
        total_movies=("type", lambda x: (x == "Movie").sum()),
        total_tv_shows=("type", lambda x: (x == "TV Show").sum())
    )
    .reset_index()
)

yearly_data = yearly_data.sort_values(
    "release_year"
).reset_index(drop=True)

# =====================================================
# 10. CALCULATE YEARLY GROWTH
# =====================================================

yearly_data["previous_year_releases"] = (
    yearly_data["total_releases"].shift(1)
)

yearly_data["yearly_growth"] = (
    yearly_data["total_releases"].pct_change() * 100
)

# =====================================================
# 11. SAVE CLEANED DATASET
# =====================================================

cleaned_path = os.path.join(
    OUTPUT_DIR, "netflix_cleaned.csv"
)

df.to_csv(cleaned_path, index=False)

# =====================================================
# 12. SAVE YEARLY RELEASE TRENDS
# =====================================================

yearly_path = os.path.join(
    OUTPUT_DIR, "yearly_release_trends.csv"
)

yearly_data.to_csv(yearly_path, index=False)

# =====================================================
# 13. FINAL RESULTS
# =====================================================

print("\n========== PREPROCESSING COMPLETED ==========")

print("\nCleaned Dataset Shape:")
print(df.shape)

print("\nYearly Dataset Shape:")
print(yearly_data.shape)

print("\nYearly Release Trends:")
print(yearly_data.tail(10))

print("\nTotal Movies:", df["type"].eq("Movie").sum())

print("Total TV Shows:", df["type"].eq("TV Show").sum())

print("\n========== SAVED FILES ==========")

print("1.", cleaned_path)
print("2.", yearly_path)

print("\nPhase 1 and Phase 2 Completed Successfully!")
