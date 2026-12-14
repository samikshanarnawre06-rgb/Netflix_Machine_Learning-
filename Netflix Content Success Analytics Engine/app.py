
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Netflix ML Dashboard",
    page_icon="🎬",
    layout="wide"
)

# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"

DATA_PATH = OUTPUT_DIR / "netflix_cleaned.csv"
MODEL_PATH = OUTPUT_DIR / "model_comparison.csv"
INSIGHTS_PATH = OUTPUT_DIR / "automated_business_insights.txt"

# ==========================================
# 3. LOAD DATA
# ==========================================

@st.cache_data
def load_data(path):
    df = pd.read_csv(path)

    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    return df

st.title("🎬 Netflix Content Analytics")
st.caption(
    "End-to-End Machine Learning and Business Intelligence Dashboard"
)

if not DATA_PATH.exists():
    st.error(
        "Cleaned dataset not found. "
        "Run data_preprocessing.py first."
    )
    st.stop()

df = load_data(DATA_PATH)

# ==========================================
# 4. SIDEBAR FILTERS
# ==========================================

st.sidebar.header("Dashboard Filters")

if "type" in df.columns:

    content_types = sorted(
        df["type"].dropna().unique().tolist()
    )

    selected_types = st.sidebar.multiselect(
        "Select Content Type",
        content_types,
        default=content_types
    )

    filtered_df = df[
        df["type"].isin(selected_types)
    ]

else:
    filtered_df = df.copy()

if "release_year" in filtered_df.columns:

    years = pd.to_numeric(
        filtered_df["release_year"],
        errors="coerce"
    ).dropna()

    if not years.empty:

        min_year = int(years.min())
        max_year = int(years.max())

        if min_year < max_year:

            selected_years = st.sidebar.slider(
                "Release Year Range",
                min_value=min_year,
                max_value=max_year,
                value=(min_year, max_year)
            )

            filtered_df = filtered_df[
                pd.to_numeric(
                    filtered_df["release_year"],
                    errors="coerce"
                ).between(*selected_years)
            ]

# ==========================================
# 5. DATASET OVERVIEW
# ==========================================

st.header("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Titles", len(filtered_df))

with col2:
    if "type" in filtered_df.columns:
        st.metric(
            "Movies",
            (filtered_df["type"] == "Movie").sum()
        )
    else:
        st.metric("Movies", "N/A")

with col3:
    if "type" in filtered_df.columns:
        st.metric(
            "TV Shows",
            (filtered_df["type"] == "TV Show").sum()
        )
    else:
        st.metric("TV Shows", "N/A")

with col4:
    st.metric("Total Columns", filtered_df.shape[1])

st.subheader("Dataset Preview")

st.dataframe(
    filtered_df.head(100),
    use_container_width=True
)

# ==========================================
# 6. CONTENT DISTRIBUTION
# ==========================================

st.header("Content Distribution")

col1, col2 = st.columns(2)

with col1:

    if "type" in filtered_df.columns:

        type_counts = (
            filtered_df["type"]
            .value_counts()
            .rename_axis("Content Type")
            .reset_index(name="Count")
        )

        fig = px.pie(
            type_counts,
            names="Content Type",
            values="Count",
            title="Movies vs TV Shows",
            hole=0.4
        )

        st.plotly_chart(fig, use_container_width=True)

with col2:

    if "release_year" in filtered_df.columns:

        year_data = filtered_df.copy()

        year_data["release_year"] = pd.to_numeric(
            year_data["release_year"],
            errors="coerce"
        )

        year_counts = (
            year_data.dropna(subset=["release_year"])
            .groupby("release_year")
            .size()
            .reset_index(name="Titles")
        )

        fig = px.line(
            year_counts,
            x="release_year",
            y="Titles",
            title="Titles by Release Year",
            markers=True
        )

        st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 7. TOP GENRES
# ==========================================

st.header("Genre Analysis")

if "listed_in" in filtered_df.columns:

    genres = (
        filtered_df["listed_in"]
        .dropna()
        .str.split(",")
        .explode()
        .str.strip()
    )

    genres = genres[
        (genres != "") &
        (genres.str.lower() != "unknown")
    ]

    genre_counts = (
        genres.value_counts()
        .head(10)
        .rename_axis("Genre")
        .reset_index(name="Titles")
    )

    if not genre_counts.empty:

        fig = px.bar(
            genre_counts.sort_values("Titles"),
            x="Titles",
            y="Genre",
            orientation="h",
            title="Top 10 Genres"
        )

        st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 8. COUNTRY ANALYSIS
# ==========================================

st.header("Country Analysis")

if "country" in filtered_df.columns:

    countries = (
        filtered_df["country"]
        .dropna()
        .str.split(",")
        .explode()
        .str.strip()
    )

    countries = countries[
        (countries != "") &
        (countries.str.lower() != "unknown")
    ]

    country_counts = (
        countries.value_counts()
        .head(10)
        .rename_axis("Country")
        .reset_index(name="Titles")
    )

    if not country_counts.empty:

        fig = px.bar(
            country_counts.sort_values("Titles"),
            x="Titles",
            y="Country",
            orientation="h",
            title="Top 10 Countries"
        )

        st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 9. MODEL PERFORMANCE
# ==========================================

st.header("Machine Learning Model Performance")

if MODEL_PATH.exists():

    model_results = pd.read_csv(MODEL_PATH)

    st.dataframe(
        model_results,
        use_container_width=True
    )

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]

    if all(
        column in model_results.columns
        for column in metric_columns
    ):

        model_long = model_results.melt(
            id_vars="Model",
            value_vars=metric_columns,
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            model_long,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            title="Model Comparison",
            range_y=[0, 1]
        )

        st.plotly_chart(fig, use_container_width=True)

else:
    st.warning(
        "Model comparison file not found. "
        "Run model_training.py first."
    )

# ==========================================
# 10. AUTOMATED BUSINESS INSIGHTS
# ==========================================

st.header("Automated Business Insights")

if INSIGHTS_PATH.exists():

    with open(
        INSIGHTS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        insights = file.read()

    st.text(insights)

else:
    st.warning(
        "Business insights report not found. "
        "Run automated_insights.py first."
    )

# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "Netflix End-to-End ML Project | "
    "Data Analytics, Machine Learning and Business Intelligence"
)
