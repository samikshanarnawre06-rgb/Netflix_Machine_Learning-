
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Netflix Segmentation Dashboard",
    page_icon="🎬",
    layout="wide"
)

# --------------------------------
# CUSTOM CSS
# --------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #141414;
    color: white;
}

h1, h2, h3 {
    color: #E50914;
}

[data-testid="stMetric"] {
    background-color: #262626;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #444;
}

[data-testid="stMetricValue"] {
    color: #E50914;
}

.stTabs [data-baseweb="tab"] {
    color: white;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# TITLE
# --------------------------------

st.markdown("""
<h1 style='text-align:center; font-size:42px;'>
🎬 NETFLIX CONTENT SEGMENTATION
</h1>
<p style='text-align:center; color:gray;'>
Data Analytics | Machine Learning | K-Means Clustering
</p>
""", unsafe_allow_html=True)

st.divider()


# --------------------------------
# LOAD DATASET
# --------------------------------

@st.cache_data
def load_data():

    feature_path = "output/netflix_features.csv"
    scaled_path = "output/netflix_scaled.csv"

    if not os.path.exists(feature_path):
        return None, None

    features = pd.read_csv(feature_path)

    scaled = None

    if os.path.exists(scaled_path):
        scaled = pd.read_csv(scaled_path)

    return features, scaled


df, scaled_df = load_data()


if df is None:
    st.error("Dataset not found! Check your output folder.")
    st.stop()


# --------------------------------
# DATASET OVERVIEW
# --------------------------------

st.subheader("📊 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", f"{len(df):,}")

if "type" in df.columns:
    col2.metric("Movies", int((df["type"] == "Movie").sum()))
    col3.metric("TV Shows", int((df["type"] == "TV Show").sum()))
else:
    col2.metric("Movies", "N/A")
    col3.metric("TV Shows", "N/A")

col4.metric("Total Features", len(df.columns))

st.markdown("### Dataset Preview")

st.dataframe(df.head(10), use_container_width=True)

with st.expander("View Dataset Information"):
    st.write("Dataset Shape:", df.shape)
    st.write("Column Names:", list(df.columns))
    st.write("Missing Values:")
    st.dataframe(df.isnull().sum().to_frame("Missing Values"))


st.divider()


# --------------------------------
# SIDEBAR FILTERS
# --------------------------------

st.sidebar.title("🎬 Dashboard Filters")

filtered_df = df.copy()

if "type" in df.columns:

    content_types = st.sidebar.multiselect(
        "Select Content Type",
        df["type"].dropna().unique(),
        default=list(df["type"].dropna().unique())
    )

    filtered_df = filtered_df[
        filtered_df["type"].isin(content_types)
    ]


if "cluster" in df.columns:

    clusters = sorted(df["cluster"].dropna().unique())

    selected_clusters = st.sidebar.multiselect(
        "Select Clusters",
        clusters,
        default=clusters
    )

    filtered_df = filtered_df[
        filtered_df["cluster"].isin(selected_clusters)
    ]


st.sidebar.markdown("---")
st.sidebar.write("Total Filtered Records:", len(filtered_df))


# --------------------------------
# TABS
# --------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "🎭 Content Analysis",
    "🌍 Country Analysis",
    "🤖 Clustering",
    "📁 Dataset"
])


# --------------------------------
# TAB 1: OVERVIEW
# --------------------------------

with tab1:

    st.subheader("Netflix Content Overview")

    c1, c2 = st.columns(2)

    if "type" in filtered_df.columns:

        with c1:

            st.markdown("### Content Type Distribution")

            type_count = filtered_df["type"].value_counts()

            fig, ax = plt.subplots()
            type_count.plot(
                kind="pie",
                autopct="%1.1f%%",
                ax=ax,
                startangle=90
            )

            ax.set_ylabel("")
            st.pyplot(fig)
            plt.close(fig)

    if "release_year" in filtered_df.columns:

        with c2:

            st.markdown("### Release Year Distribution")

            year_data = pd.to_numeric(
                filtered_df["release_year"],
                errors="coerce"
            ).dropna()

            fig, ax = plt.subplots()

            ax.hist(year_data, bins=20)
            ax.set_xlabel("Release Year")
            ax.set_ylabel("Number of Titles")

            st.pyplot(fig)
            plt.close(fig)


# --------------------------------
# TAB 2: CONTENT ANALYSIS
# --------------------------------

with tab2:

    st.subheader("Content Analysis")

    if "type" in filtered_df.columns:

        st.markdown("### Movies vs TV Shows")

        fig, ax = plt.subplots()

        sns.countplot(
            data=filtered_df,
            x="type",
            ax=ax
        )

        ax.set_xlabel("Content Type")
        ax.set_ylabel("Count")

        st.pyplot(fig)
        plt.close(fig)

    if "listed_in" in filtered_df.columns:

        st.markdown("### Top 10 Genres")

        genres = (
            filtered_df["listed_in"]
            .dropna()
            .str.split(", ")
            .explode()
            .value_counts()
            .head(10)
        )

        fig, ax = plt.subplots()

        genres.sort_values().plot(
            kind="barh",
            ax=ax
        )

        ax.set_xlabel("Number of Titles")
        ax.set_ylabel("Genre")

        st.pyplot(fig)
        plt.close(fig)


# --------------------------------
# TAB 3: COUNTRY ANALYSIS
# --------------------------------

with tab3:

    st.subheader("🌍 Country Analysis")

    if "country" in filtered_df.columns:

        countries = (
            filtered_df["country"]
            .dropna()
            .str.split(", ")
            .explode()
            .value_counts()
            .head(10)
        )

        st.markdown("### Top 10 Content Producing Countries")

        fig, ax = plt.subplots()

        countries.sort_values().plot(
            kind="barh",
            ax=ax
        )

        ax.set_xlabel("Number of Titles")
        ax.set_ylabel("Country")

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.info("Country column is not available.")


# --------------------------------
# TAB 4: CLUSTERING
# --------------------------------

with tab4:

    st.subheader("🤖 K-Means Clustering Analysis")

    if "cluster" in df.columns:

        st.markdown("### Cluster Distribution")

        cluster_count = (
            filtered_df["cluster"]
            .value_counts()
            .sort_index()
        )

        fig, ax = plt.subplots()

        cluster_count.plot(
            kind="bar",
            ax=ax
        )

        ax.set_xlabel("Cluster")
        ax.set_ylabel("Number of Titles")

        st.pyplot(fig)
        plt.close(fig)

        st.markdown("### Cluster Details")

        st.dataframe(
            filtered_df.groupby("cluster").size().reset_index(
                name="Total Titles"
            ),
            use_container_width=True
        )

    else:

        st.warning(
            "Cluster column is missing from netflix_features.csv. "
            "Please add your K-Means cluster labels to this file."
        )


# --------------------------------
# TAB 5: DATASET
# --------------------------------

with tab5:

    st.subheader("📁 Complete Dataset")

    st.dataframe(
        filtered_df,
        use_container_width=True
    )

    csv = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Dataset",
        data=csv,
        file_name="netflix_filtered_dataset.csv",
        mime="text/csv"
    )


# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.markdown("""
<p style='text-align:center; color:gray;'>
Netflix Content Segmentation Project |
Python | Pandas | Matplotlib | Seaborn | Streamlit
</p>
""", unsafe_allow_html=True)
