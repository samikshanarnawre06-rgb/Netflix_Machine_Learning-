
import pandas as pd
import joblib

# Load cleaned dataset
df = pd.read_csv("output/netflix_cleaned.csv")

# Load similarity matrix
similarity_matrix = joblib.load("model/similarity_matrix.pkl")


def recommend_content(title, number_of_recommendations=5):

    # Find matching title
    matches = df[df["title"].str.lower() == title.lower()]

    if matches.empty:
        return "Title not found in Netflix dataset."

    # Use the first matching record
    index = matches.index[0]

    # Get similarity scores
    scores = list(enumerate(similarity_matrix[index]))

    # Sort by similarity score
    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    # Exclude the selected title itself
    scores = [
        item for item in scores
        if item[0] != index
    ]

    # Get top recommendations
    top_indices = [item[0] for item in scores[:number_of_recommendations]]

    recommendations = df.iloc[top_indices][
        ["title", "type", "listed_in", "release_year"]
    ]

    return recommendations.reset_index(drop=True)


# Test recommendation function
if __name__ == "__main__":

    movie_name = input("Enter a Netflix movie or TV show name: ")

    result = recommend_content(movie_name)

    print("\nRecommended Content:")
    print(result)
