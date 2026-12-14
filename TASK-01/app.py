
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Netflix Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# Load dataset and model
@st.cache_resource
def load_data():
    df = pd.read_csv("output/netflix_cleaned.csv")
    similarity_matrix = joblib.load("model/similarity_matrix.pkl")
    return df, similarity_matrix

df, similarity_matrix = load_data()


# Recommendation function
def recommend_content(title, number_of_recommendations=5):

    matches = df[
        df["title"].str.lower() == title.lower()
    ]

    if matches.empty:
        return None

    index = matches.index[0]

    scores = list(enumerate(similarity_matrix[index]))

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    scores = [
        item for item in scores
        if item[0] != index
    ]

    top_indices = [
        item[0] for item in scores[:number_of_recommendations]
    ]

    return df.iloc[top_indices]


# Website heading
st.title("🎬 Netflix Content Recommendation System")

st.write(
    "Discover movies and TV shows similar to your favourite Netflix content."
)

st.divider()

# User input
movie_list = sorted(df["title"].dropna().unique())

selected_movie = st.selectbox(
    "Select a Movie or TV Show:",
    movie_list
)

number = st.slider(
    "Number of Recommendations",
    min_value=1,
    max_value=10,
    value=5
)

# Recommendation button
if st.button("Get Recommendations", type="primary"):

    recommendations = recommend_content(selected_movie, number)

    if recommendations is not None and not recommendations.empty:

        st.subheader("✨ Recommended Content")

        for _, row in recommendations.iterrows():

            st.markdown(f"### 🎥 {row['title']}")

            st.write("**Type:**", row["type"])
            st.write("**Release Year:**", row.get("release_year", "N/A"))
            st.write("**Genre:**", row["listed_in"])
            st.write("**Description:**", row["description"])

            st.divider()

    else:
        st.warning("No recommendations found.")

st.caption("Built with Python, Pandas, Scikit-learn and Streamlit.")
