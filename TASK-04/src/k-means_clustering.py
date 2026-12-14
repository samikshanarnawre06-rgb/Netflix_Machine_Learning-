
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# File paths
INPUT_PATH = BASE_DIR / "output" / "netflix_scaled.csv"
OUTPUT_PATH = BASE_DIR / "output" / "netflix_clustered.csv"

# Load scaled data
df = pd.read_csv(INPUT_PATH)

# Apply K-Means
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)

df["cluster"] = kmeans.fit_predict(df)

# Evaluate clustering
score = silhouette_score(df.drop(columns=["cluster"]), df["cluster"])

print("Clustering completed successfully!")
print("\nCluster distribution:")
print(df["cluster"].value_counts().sort_index())

print("\nSilhouette Score:", score)

# Save clustered data
df.to_csv(OUTPUT_PATH, index=False)

print("\nFile saved:", OUTPUT_PATH)
