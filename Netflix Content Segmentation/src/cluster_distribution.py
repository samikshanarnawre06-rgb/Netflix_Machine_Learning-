
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# File paths
INPUT_PATH = BASE_DIR / "output" / "netflix_clustered.csv"
OUTPUT_PATH = BASE_DIR / "output" / "cluster_distribution.png"

# Load data
df = pd.read_csv(INPUT_PATH)

# Count titles in each cluster
cluster_counts = df["cluster"].value_counts().sort_index()

print("Netflix Cluster Distribution:")
print(cluster_counts)

# Create bar chart
plt.figure(figsize=(9, 5))

cluster_counts.plot(
    kind="bar",
    edgecolor="black"
)

plt.title("Netflix Titles Distribution by Cluster")
plt.xlabel("Cluster")
plt.ylabel("Number of Titles")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)

# Save chart
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")

plt.show()

print("\nCluster distribution chart saved successfully!")
print("File location:", OUTPUT_PATH)
