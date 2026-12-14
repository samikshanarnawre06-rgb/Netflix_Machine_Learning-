
import streamlit as st
import pandas as pd
import joblib
import os

# PAGE SETTINGS
st.set_page_config(
    page_title="Netflix Audience Rating Prediction",
    page_icon="🎬",
    layout="wide"
)

# WEBSITE CSS
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080808, #240609, #080808);
    color: white;
}
.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}
h1 {
    color: #E50914 !important;
    text-align: center;
    font-weight: 900 !important;
}
h2, h3, p, label {
    color: white !important;
}
.poster-title {
    text-align: center;
    font-weight: bold;
    margin-top: 8px;
}
.result-card {
    background: #242424;
    border: 1px solid #E50914;
    border-radius: 15px;
    padding: 25px;
    text-align: center;
}
.footer {
    text-align: center;
    color: #aaa;
    margin-top: 40px;
    padding: 20px;
    border-top: 1px solid #444;
}
.stFormSubmitButton button {
    background: #E50914 !important;
    color: white !important;
    border-radius: 8px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# HEADER
st.markdown(
    "<h1>NETFLIX AUDIENCE RATING PREDICTION</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;font-size:18px;'>"
    "Explore Netflix content and predict audience ratings using Machine Learning."
    "</p>",
    unsafe_allow_html=True
)

st.divider()

# TV SHOWS
st.markdown("## 📺 Popular TV Shows")

tv_shows = [
    ("Stranger Things", "2016",
     "https://image.tmdb.org/t/p/w500/49WJfeN0moxb9IPfGn8AIqMGskD.jpg"),
    ("Wednesday", "2022",
     "https://image.tmdb.org/t/p/w500/9PFonBhy4cQy7Jz20NpMygczOkv.jpg"),
    ("Money Heist", "2017",
     "https://image.tmdb.org/t/p/w500/reEMJA1uzscCbkpeRJeTT2bjqUp.jpg")
]

cols = st.columns(3)

for col, show in zip(cols, tv_shows):
    with col:
        with st.container(border=True):
            st.image(show[2], use_container_width=True)
            st.markdown(
                f"<p class='poster-title'>{show[0]}</p>",
                unsafe_allow_html=True
            )
            st.caption(f"TV Show | {show[1]}")

st.divider()

# MOVIES
st.markdown("## 🎬 Popular Movies")

movies = [
    ("Extraction", "2020",
     "https://image.tmdb.org/t/p/w500/nygOUcBKPHFTbMhy4eOW2Ie2iB.jpg"),
    ("The Gray Man", "2022",
     "https://image.tmdb.org/t/p/w500/8cXbitsS6dWQ5gfMTYZneqWa9Z5.jpg"),
    ("Red Notice", "2021",
     "https://image.tmdb.org/t/p/w500/lAXONuqg41NwUMuzMiFvicDET9Y.jpg")
]

cols = st.columns(3)

for col, movie in zip(cols, movies):
    with col:
        with st.container(border=True):
            st.image(movie[2], use_container_width=True)
            st.markdown(
                f"<p class='poster-title'>{movie[0]}</p>",
                unsafe_allow_html=True
            )
            st.caption(f"Movie | {movie[1]}")

st.divider()

# LOAD MODEL
MODEL_PATH = "models/best_rating_model.pkl"

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

model = load_model()

# PREDICTION SECTION
st.markdown("## 🔍 Predict Audience Rating")

st.write("Enter content details below.")

if model is None:
    st.error("Model not found! Check models/best_rating_model.pkl")

else:
    with st.form("rating_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            content_type = st.selectbox(
                "Content Type",
                ["Movie", "TV Show"]
            )

            release_year = st.number_input(
                "Release Year",
                min_value=1920,
                max_value=2030,
                value=2024
            )

            country = st.text_input(
                "Country",
                value="United States"
            )

        with col2:
            duration = st.text_input(
                "Duration",
                value="120 min",
                help="Example: 120 min or 2 Seasons"
            )

            genre = st.text_input(
                "Genre",
                value="Dramas, International Movies"
            )

        submit = st.form_submit_button(
            "PREDICT AUDIENCE RATING",
            use_container_width=True
        )

    if submit:

        if not country.strip() or not genre.strip() or not duration.strip():
            st.warning("Please fill in all details.")

        else:
            duration_value = pd.Series(
                [duration]
            ).astype("string").str.extract(
                r"(\d+)", expand=False
            )

            duration_value = pd.to_numeric(
                duration_value, errors="coerce"
            )

            if pd.isna(duration_value.iloc[0]):
                st.error("Enter a valid duration, e.g. 120 min or 2 Seasons.")

            else:
                input_data = pd.DataFrame({
                    "type": [content_type],
                    "release_year": [release_year],
                    "duration": [duration_value.iloc[0]],
                    "country": [country],
                    "listed_in": [genre]
                })

                prediction = model.predict(input_data)[0]

                st.divider()

                st.markdown(
                    f"""
                    <div class="result-card">
                        <h2 style="color:#E50914;">Prediction Successful!</h2>
                        <h1 style="color:white !important;">{prediction}</h1>
                        <p>Predicted Audience Rating</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.success("Audience rating prediction completed!")
                st.info(
                    "This is an ML model prediction, not an official Netflix rating."
                )

# FOOTER
st.markdown("""
<div class="footer">
    <h3>Netflix Audience Rating Classification</h3>
    <p>Python | Pandas | Scikit-learn | Streamlit</p>
    <p>Decision Tree | Random Forest | Hyperparameter Tuning</p>
</div>
""", unsafe_allow_html=True)
