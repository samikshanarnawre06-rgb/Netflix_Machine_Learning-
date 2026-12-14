
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# File paths
FEATURE_PATH = BASE_DIR / "output" / "netflix_features.csv"
CLUSTER_PATH = BASE_DIR / "output" / "netflix_clustered.csv"
OUTPUT_PATH = BASE_DIR / "output" / "cluster_summary.csv"

# Load datasets
features = pd.read_csv(FEATURE_PATH)
clusters = pd.read_csv(CLUSTER_PATH)

# Check rows
if len(features) != len(clusters):
    raise ValueError("Feature and cluster files have different row counts!")

# Add cluster labels
features["cluster"] = clusters["cluster"].to_numpy()

# Analyze clusters
summary = features.groupby("cluster").agg(
    total_titles=("cluster", "count"),
    average_release_year=("release_year", "mean"),
    average_duration=("duration_value", "mean"),
    movie_percentage=("is_movie", "mean")
).reset_index()

# Convert movie percentage into percentage
summary["movie_percentage"] = summary["movie_percentage"] * 100

# Display result
print("\nNETFLIX CLUSTER ANALYSIS")
print(summary.round(2))

# Save result
summary.to_csv(OUTPUT_PATH, index=False)

print("\nCluster analysis completed!")
print("Summary saved at:", OUTPUT_PATH)
