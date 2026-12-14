
import pandas as pd
import os
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load cleaned dataset
df = pd.read_csv("output/netflix_cleaned.csv")

# Handle missing content features
df["content_features"] = df["content_features"].fillna("")

# Create TF-IDF model
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

tfidf_matrix = tfidf.fit_transform(df["content_features"])

# Calculate cosine similarity
similarity_matrix = cosine_similarity(tfidf_matrix)

# Create model folder
os.makedirs("model", exist_ok=True)

# Save trained model and similarity matrix
joblib.dump(tfidf, "model/tfidf_vectorizer.pkl")
joblib.dump(similarity_matrix, "model/similarity_matrix.pkl")

# Save titles for recommendations
df[["title", "type"]].to_csv(
    "model/movie_titles.csv",
    index=False
)

print("TF-IDF Vectorization Completed!")
print("TF-IDF Matrix Shape:", tfidf_matrix.shape)
print("Similarity Matrix Shape:", similarity_matrix.shape)
print("Models saved successfully!")
