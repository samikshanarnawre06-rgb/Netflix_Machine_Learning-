
import pandas as pd
from sklearn.cluster import KMeans

# Load datasets
features = pd.read_csv("output/netflix_features.csv")
scaled = pd.read_csv("output/netflix_scaled.csv")

print("Features shape:", features.shape)
print("Scaled shape:", scaled.shape)

# Check whether row counts match
if len(features) != len(scaled):
    raise ValueError("Features and scaled datasets have different row counts!")

# Apply K-Means clustering
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(scaled)

# Add cluster labels
features["cluster"] = clusters

# Save updated dataset
features.to_csv(
    "output/netflix_features.csv",
    index=False
)

print("\nClustering completed successfully!")
print("\nCluster Distribution:")
print(features["cluster"].value_counts().sort_index())

print("\nUpdated dataset saved successfully!")
