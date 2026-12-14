
import streamlit as st
import pandas as pd
import joblib
import os

# PAGE SETTINGS
st.set_page_config(
    page_title="Netflix Content Prediction",
    page_icon="🎬",
    layout="wide"
)

# WEBSITE DESIGN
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
    color: white;
    margin-top: 8px;
}
.stButton button, .stFormSubmitButton button {
    background: #E50914;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: bold;
}
.footer {
    text-align: center;
    color: #aaaaaa;
    padding: 25px;
    margin-top: 40px;
    border-top: 1px solid #444;
}
</style>
""", unsafe_allow_html=True)

# HEADER
st.markdown(
    "<h1>NETFLIX CONTENT PREDICTION</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align:center;font-size:18px;'>"
    "Explore Movies and TV Shows | Powered by Machine Learning"
    "</p>",
    unsafe_allow_html=True
)

st.divider()

# POSTER DATA
tv_shows = [
    {
        "name": "Stranger Things",
        "year": "2016",
        "image": "https://image.tmdb.org/t/p/w500/u3bZgnGQ9T01sWNhyveQz0wH0Hl.jpg"
    },
    {
        "name": "Wednesday",
        "year": "2022",
        "image": "https://image.tmdb.org/t/p/w500/9PFonBhy4cQy7Jz20NpMygczOkv.jpg"
    },
    {
        "name": "Money Heist",
        "year": "2017",
        "image": "https://image.tmdb.org/t/p/w500/reEMJA1uzscCbkpeRJeTT2bjqUp.jpg"
    }
]

movies = [
    {
        "name": "Extraction",
        "year": "2020",
        "image": "https://image.tmdb.org/t/p/w500/nygOUcBKPHFTbMhy4eOW2Ie2iB.jpg"
    },
    {
        "name": "The Gray Man",
        "year": "2022",
        "image": "https://image.tmdb.org/t/p/w500/8cXbitsS6dWQ5gfMTYZneqWa9Z5.jpg"
    },
    {
        "name": "Red Notice",
        "year": "2021",
        "image": "https://image.tmdb.org/t/p/w500/lAXONuqg41NwUMuzMiFvicDET9Y.jpg"
    }
]

# TV SHOW GALLERY
st.markdown("## 📺 Popular TV Shows")

cols = st.columns(3)

for col, show in zip(cols, tv_shows):
    with col:
        with st.container(border=True):
            st.image(show["image"], use_container_width=True)
            st.markdown(
                f"<p class='poster-title'>{show['name']}</p>",
                unsafe_allow_html=True
            )
            st.caption(f"TV Show | {show['year']}")

st.divider()

# MOVIE GALLERY
st.markdown("## 🎬 Popular Movies")

cols = st.columns(3)

for col, movie in zip(cols, movies):
    with col:
        with st.container(border=True):
            st.image(movie["image"], use_container_width=True)
            st.markdown(
                f"<p class='poster-title'>{movie['name']}</p>",
                unsafe_allow_html=True
            )
            st.caption(f"Movie | {movie['year']}")

st.divider()

# LOAD MACHINE LEARNING MODEL
MODEL_PATH = "models/best_model.pkl"

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

model = load_model()

# PREDICTION SECTION
st.markdown("## 🔍 Predict Movie or TV Show")

st.write("Enter content details below to predict its type.")

if model is None:
    st.error("Model not found. Check models/best_model.pkl")

else:
    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            release_year = st.number_input(
                "Release Year",
                min_value=1920,
                max_value=2030,
                value=2024
            )

            rating = st.selectbox(
                "Content Rating",
                [
                    "TV-MA", "TV-14", "TV-PG", "R",
                    "PG-13", "PG", "G", "TV-Y",
                    "TV-Y7", "TV-G", "Unknown"
                ]
            )

        with col2:
            duration = st.text_input(
                "Duration",
                value="120 min",
                help="Example: 120 min or 2 Seasons"
            )

            listed_in = st.text_input(
                "Genre",
                value="Dramas, International Movies"
            )

        submit = st.form_submit_button(
            "PREDICT CONTENT TYPE",
            use_container_width=True
        )

    if submit:

        if not duration.strip() or not listed_in.strip():
            st.warning("Please enter all details.")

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
                st.error(
                    "Invalid duration. Example: 120 min or 2 Seasons."
                )

            else:
                input_data = pd.DataFrame({
                    "release_year": [release_year],
                    "rating": [rating],
                    "duration": [duration_value.iloc[0]],
                    "listed_in": [listed_in]
                })

                prediction = model.predict(input_data)[0]

                st.divider()

                if prediction == "Movie":
                    st.success("🎬 Prediction: MOVIE")
                else:
                    st.success("📺 Prediction: TV SHOW")

                st.balloons()

# FOOTER
st.markdown("""
<div class="footer">
    <h3>Netflix Content Prediction</h3>
    <p>Developed using Python | Machine Learning | Streamlit</p>
    <p>Logistic Regression | Random Forest</p>
</div>
""", unsafe_allow_html=True)
