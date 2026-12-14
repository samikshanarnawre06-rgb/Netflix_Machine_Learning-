
# Netflix Content Segmentation Using K-Means Clustering

## Project Overview
This project focuses on segmenting Netflix movies and TV shows using Unsupervised Machine Learning.

K-Means Clustering is used to group similar Netflix content based on selected features.

## Project Objectives
- Understand Netflix content distribution.
- Perform data preprocessing and feature engineering.
- Apply K-Means clustering.
- Visualize clusters using PCA.
- Analyze cluster characteristics.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- VS Code

## Machine Learning Techniques
- Data Cleaning
- One-Hot Encoding
- Feature Scaling
- Elbow Method
- K-Means Clustering
- PCA Visualization
- Silhouette Score

## Project Structure

Netflix_Clustering_task-4/
│
├── dataset/
│   └── netflix_titles.csv
│
├── src/
│   ├── feature_engineering.py
│   ├── clustering_model.py
│   ├── elbow_method.py
│   ├── kmeans_clustering.py
│   ├── cluster_visualization.py
│   ├── cluster_analysis.py
│   └── cluster_distribution.py
│
├── output/
│   ├── netflix_features.csv
│   ├── netflix_scaled.csv
│   ├── netflix_clustered.csv
│   ├── netflix_clusters.png
│   ├── cluster_summary.csv
│   └── cluster_distribution.png
│
├── requirements.txt
└── README.md

## How to Run the Project

### 1. Install libraries
pip install -r requirements.txt

### 2. Run feature engineering
python src/feature_engineering.py

### 3. Scale features
python src/clustering_model.py

### 4. Apply K-Means
python src/kmeans_clustering.py

### 5. Visualize clusters
python src/cluster_visualization.py

### 6. Analyze clusters
python src/cluster_analysis.py

### 7. Visualize cluster distribution
python src/cluster_distribution.py

## Results
The project groups Netflix content into clusters using K-Means.

PCA visualization and cluster analysis help understand the resulting groups.

## Conclusion
This project demonstrates the use of unsupervised machine learning for content segmentation and exploratory data analysis.
