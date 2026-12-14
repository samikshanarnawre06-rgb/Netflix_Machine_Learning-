
# =====================================================
# NETFLIX FUTURE CONTENT FORECASTING
# PHASE 3: TIME-BASED FEATURE ENGINEERING
# =====================================================

import pandas as pd
import numpy as np
import os

# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_PATH = os.path.join(
    BASE_DIR, "output", "yearly_release_trends.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =====================================================
# 2. LOAD YEARLY DATASET
# =====================================================

print("\nLoading Yearly Netflix Data...")

df = pd.read_csv(INPUT_PATH)

print("Dataset Loaded Successfully!")

print("\nOriginal Dataset:")
print(df.head())

# =====================================================
# 3. SORT DATA BY YEAR
# =====================================================

df = df.sort_values("release_year").reset_index(drop=True)

# =====================================================
# 4. CREATE YEAR TREND FEATURE
# =====================================================

df["year_trend"] = (
    df["release_year"] - df["release_year"].min()
)

# =====================================================
# 5. CREATE LAG FEATURES
# =====================================================

# Previous year's releases
df["lag_1"] = df["total_releases"].shift(1)

# Releases from 2 years ago
df["lag_2"] = df["total_releases"].shift(2)

# Releases from 3 years ago
df["lag_3"] = df["total_releases"].shift(3)

# =====================================================
# 6. CREATE ROLLING AVERAGE FEATURES
# =====================================================

# Average releases from previous 3 years
df["rolling_mean_3"] = (
    df["total_releases"]
    .shift(1)
    .rolling(window=3)
    .mean()
)

# Average releases from previous 5 years
df["rolling_mean_5"] = (
    df["total_releases"]
    .shift(1)
    .rolling(window=5)
    .mean()
)

# =====================================================
# 7. CREATE YEARLY GROWTH FEATURE
# =====================================================

df["growth_rate"] = (
    df["total_releases"]
    .pct_change() * 100
)

# =====================================================
# 8. REMOVE MISSING VALUES
# =====================================================

df = df.dropna().reset_index(drop=True)

# =====================================================
# 9. SAVE FEATURE ENGINEERING DATASET
# =====================================================

OUTPUT_PATH = os.path.join(
    OUTPUT_DIR,
    "netflix_time_features.csv"
)

df.to_csv(OUTPUT_PATH, index=False)

# =====================================================
# 10. DISPLAY RESULTS
# =====================================================

print("\n========== FEATURE ENGINEERING COMPLETED ==========")

print("\nDataset Shape:")
print(df.shape)

print("\nNew Features:")
print(df.columns.tolist())

print("\nFeature Dataset Preview:")
print(df.head())

print("\nFeature Dataset Saved Successfully!")
print(OUTPUT_PATH)
