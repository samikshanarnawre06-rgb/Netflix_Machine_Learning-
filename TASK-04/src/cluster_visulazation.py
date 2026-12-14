
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.decomposition import PCA

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# File paths
SCALED_PATH = BASE_DIR / "output" / "netflix_scaled.csv"
CLUSTER_PATH = BASE_DIR / "output" / "netflix_clustered.csv"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

# Check files
if not SCALED_PATH.exists():
    raise FileNotFoundError("netflix_scaled.csv not found!")

if not CLUSTER_PATH.exists():
    raise FileNotFoundError(
        "netflix_clustered.csv not found! Run kmeans_clustering.py first."
    )

# Load datasets
X = pd.read_csv(SCALED_PATH)
cluster_data = pd.read_csv(CLUSTER_PATH)

# Check row count
if len(X) != len(cluster_data):
    raise ValueError("Both files must have the same number of rows!")

if "cluster" not in cluster_data.columns:
    raise ValueError("Cluster column not found!")

# Apply PCA
pca = PCA(n_components=2)
pca_result = pca.fit_transform(X)

# Create visualization dataframe
visual_df = pd.DataFrame({
    "PC1": pca_result[:, 0],
    "PC2": pca_result[:, 1],
    "Cluster": cluster_data["cluster"].to_numpy()
})

# Plot clusters
plt.figure(figsize=(10, 7))

sns.scatterplot(
    data=visual_df,
    x="PC1",
    y="PC2",
    hue="Cluster",
    palette="viridis",
    s=40,
    alpha=0.7
)

plt.title("Netflix Content Clustering Visualization")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(title="Cluster")
plt.grid(alpha=0.2)

# Save graph
output_path = OUTPUT_DIR / "netflix_clusters.png"

plt.savefig(output_path, dpi=300, bbox_inches="tight")

plt.show()

print("Cluster visualization completed!")
print("Graph saved at:", output_path)

print(
    "Explained variance:",
    round(sum(pca.explained_variance_ratio_) * 100, 2),
    "%"
)
