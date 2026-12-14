
# Netflix Content Segmentation Using K-Means Clustering

## 1. Project Objective
The objective of this project is to segment Netflix content into different groups using an unsupervised machine learning algorithm.

## 2. Dataset
Dataset: Netflix Titles Dataset

The dataset contains information about:
- Show ID
- Type
- Title
- Director
- Cast
- Country
- Release Year
- Rating
- Duration
- Genre

## 3. Data Preprocessing
- Handled missing values.
- Selected important features.
- Extracted country and genre information.
- Converted categorical variables using One-Hot Encoding.
- Converted duration into numerical values.

## 4. Feature Scaling
StandardScaler was used to bring numerical features onto a similar scale.

## 5. Clustering Algorithm
K-Means Clustering was used to divide Netflix content into different groups.

## 6. Cluster Visualization
PCA was used to reduce the feature dimensions to two components for visualization.

## 7. Cluster Analysis
Analyzed:
- Number of titles in each cluster.
- Average release year.
- Average duration value.
- Movie percentage.

## 8. Results
The clustering algorithm grouped Netflix titles into different clusters based on their selected features.

The cluster distribution and PCA visualization were used to understand the groups.

## 9. Conclusion
This project demonstrates how unsupervised machine learning can be used to segment content based on similarities in its features.

The analysis can help understand patterns in a content catalog and support content exploration.
