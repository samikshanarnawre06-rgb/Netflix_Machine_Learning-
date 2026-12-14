
import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Netflix Analytics Dashboard",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

FILES = {
    "cleaned": os.path.join(OUTPUT_DIR, "netflix_cleaned.csv"),
    "yearly": os.path.join(OUTPUT_DIR, "yearly_release_trends.csv"),
    "forecast": os.path.join(OUTPUT_DIR, "forecast_results.csv"),
    "evaluation": os.path.join(
        OUTPUT_DIR, "model_evaluation_detailed.csv"
    )
}

# ==========================================
# 3. PROFESSIONAL CSS
# ==========================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #101010;
    color: #FFFFFF;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #181818;
    border-right: 1px solid #333333;
}

/* Sidebar title */
.sidebar-title {
    color: #E50914;
    font-size: 30px;
    font-weight: 900;
    text-align: center;
}

/* Sidebar navigation */
[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 10px;
}

/* Navigation buttons */
[data-testid="stSidebar"] div[role="radiogroup"] label {
    background-color: #242424;
    border: 1px solid #383838;
    border-radius: 9px;
    padding: 12px 14px;
    transition: all 0.2s ease;
}

/* Navigation hover */
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background-color: #45191C !important;
    border-color: #E50914 !important;
}

/* Selected navigation */
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background-color: #E50914 !important;
    border: 1px solid #E50914 !important;
}

/* Selected navigation text */
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: white !important;
    font-weight: bold !important;
}

/* Navigation text */
[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: white !important;
}

/* Main heading */
.main-title {
    font-size: 36px;
    font-weight: 900;
    color: #E50914;
    letter-spacing: 1px;
}

.subtitle {
    color: #BDBDBD;
    font-size: 15px;
}

/* KPI Cards */
.metric-card {
    background: linear-gradient(135deg, #292929, #181818);
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #414141;
    min-height: 125px;
    transition: 0.3s;
}

.metric-card:hover {
    border-color: #E50914;
    transform: translateY(-3px);
}

.metric-label {
    color: #BBBBBB;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #FFFFFF;
    font-size: 29px;
    font-weight: 800;
    margin-top: 10px;
}

/* Main and download buttons */
.stButton > button,
.stDownloadButton > button {
    background-color: #E50914 !important;
    color: white !important;
    border: 1px solid #E50914 !important;
    border-radius: 8px !important;
    font-weight: bold !important;
    transition: 0.2s ease !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #B20710 !important;
    border-color: white !important;
    color: white !important;
    transform: translateY(-2px);
}

/* Focus */
.stButton > button:focus,
.stDownloadButton > button:focus {
    box-shadow: 0 0 0 3px rgba(229, 9, 20, 0.35) !important;
}

/* Select boxes and multiselect */
div[data-baseweb="select"] > div {
    background-color: #242424;
    border-color: #555555;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #383838;
    border-radius: 10px;
}

/* Section spacing */
hr {
    border-color: #383838;
}

/* Footer */
.footer {
    text-align: center;
    color: #888888;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. LOAD DATA
# ==========================================

@st.cache_data
def load_csv(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


cleaned_df = load_csv(FILES["cleaned"])
yearly_df = load_csv(FILES["yearly"])
forecast_df = load_csv(FILES["forecast"])
evaluation_df = load_csv(FILES["evaluation"])

# ==========================================
# 5. PLOTLY THEME
# ==========================================

PLOT_LAYOUT = {
    "template": "plotly_dark",
    "paper_bgcolor": "#181818",
    "plot_bgcolor": "#181818",
    "font": {"color": "white"},
    "margin": dict(l=20, r=20, t=45, b=20)
}

# ==========================================
# 6. KPI CARD FUNCTION
# ==========================================

def metric_card(label, value):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# 7. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown(
        "<div class='sidebar-title'>🎬 NETFLIX</div>",
        unsafe_allow_html=True
    )

    st.caption("CONTENT ANALYTICS & FORECASTING")

    st.markdown("---")

    page = st.radio(
        "DASHBOARD MENU",
        [
            "Executive Overview",
            "Dataset Explorer",
            "Historical Analysis",
            "Future Forecast",
            "Model Performance"
        ],
        key="dashboard_navigation"
    )

    st.markdown("---")

    st.markdown("### Project Details")
    st.write("**Domain:** Data Science")
    st.write("**Models:** ML & ARIMA")
    st.write("**Interface:** Streamlit")

    st.markdown("---")
    st.caption("Netflix Content Forecasting Project")


# ==========================================
# 8. HEADER
# ==========================================

st.markdown(
    "<div class='main-title'>NETFLIX CONTENT ANALYTICS</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>"
    "Historical Analysis | Machine Learning | Future Forecasting"
    "</div>",
    unsafe_allow_html=True
)

st.markdown("---")


# ==========================================
# PAGE 1: EXECUTIVE OVERVIEW
# ==========================================

if page == "Executive Overview":

    st.header("📊 Executive Overview")

    if cleaned_df is not None:

        total_titles = len(cleaned_df)

        movies = (
            cleaned_df["type"].eq("Movie").sum()
            if "type" in cleaned_df.columns else 0
        )

        shows = (
            cleaned_df["type"].eq("TV Show").sum()
            if "type" in cleaned_df.columns else 0
        )

        missing = int(cleaned_df.isnull().sum().sum())

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            metric_card("TOTAL TITLES", f"{total_titles:,}")

        with col2:
            metric_card("TOTAL MOVIES", f"{movies:,}")

        with col3:
            metric_card("TOTAL TV SHOWS", f"{shows:,}")

        with col4:
            metric_card("MISSING VALUES", f"{missing:,}")

        st.markdown("---")

        left, right = st.columns(2)

        with left:

            st.subheader("Content Distribution")

            content = pd.DataFrame({
                "Content Type": ["Movies", "TV Shows"],
                "Count": [movies, shows]
            })

            fig = px.pie(
                content,
                names="Content Type",
                values="Count",
                hole=0.65,
                color_discrete_sequence=["#E50914", "#555555"]
            )

            fig.update_layout(**PLOT_LAYOUT)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            st.subheader("Historical Release Trend")

            if yearly_df is not None:

                fig = px.area(
                    yearly_df,
                    x="release_year",
                    y="total_releases",
                    markers=True,
                    color_discrete_sequence=["#E50914"]
                )

                fig.update_layout(**PLOT_LAYOUT)

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        st.markdown("---")

        st.subheader("Dataset Preview")

        st.dataframe(
            cleaned_df.head(10),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.error("Cleaned dataset not found.")


# ==========================================
# PAGE 2: DATASET EXPLORER
# ==========================================

elif page == "Dataset Explorer":

    st.header("📁 Dataset Explorer")

    if cleaned_df is not None:

        col1, col2, col3 = st.columns(3)

        with col1:
            metric_card("TOTAL ROWS", f"{len(cleaned_df):,}")

        with col2:
            metric_card("TOTAL COLUMNS", f"{cleaned_df.shape[1]}")

        with col3:
            metric_card(
                "DUPLICATE ROWS",
                f"{cleaned_df.duplicated().sum():,}"
            )

        st.markdown("---")

        st.subheader("Interactive Dataset Filters")

        filtered = cleaned_df.copy()

        if "type" in filtered.columns:

            types = sorted(
                filtered["type"].dropna().unique().tolist()
            )

            selected_types = st.multiselect(
                "Select Content Type",
                types,
                default=types
            )

            filtered = filtered[
                filtered["type"].isin(selected_types)
            ]

        if "release_year" in filtered.columns and not filtered.empty:

            min_year = int(filtered["release_year"].min())
            max_year = int(filtered["release_year"].max())

            year_range = st.slider(
                "Release Year Range",
                min_year,
                max_year,
                (min_year, max_year)
            )

            filtered = filtered[
                filtered["release_year"].between(
                    year_range[0],
                    year_range[1]
                )
            ]

        st.write(f"Filtered records: {len(filtered):,}")

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇ Download Filtered Dataset",
            filtered.to_csv(index=False).encode("utf-8"),
            "netflix_filtered_dataset.csv",
            "text/csv"
        )

        st.markdown("---")

        st.subheader("Data Quality Report")

        quality = pd.DataFrame({
            "Column": cleaned_df.columns,
            "Data Type": cleaned_df.dtypes.astype(str).values,
            "Missing Values": cleaned_df.isnull().sum().values,
            "Missing Percentage": (
                cleaned_df.isnull().mean().values * 100
            ).round(2)
        })

        st.dataframe(
            quality,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.error("Netflix cleaned dataset not found.")


# ==========================================
# PAGE 3: HISTORICAL ANALYSIS
# ==========================================

elif page == "Historical Analysis":

    st.header("📈 Historical Content Analysis")

    if yearly_df is not None:

        min_year = int(yearly_df["release_year"].min())
        max_year = int(yearly_df["release_year"].max())

        selected_years = st.slider(
            "Select Year Range",
            min_year,
            max_year,
            (min_year, max_year)
        )

        trend = yearly_df[
            yearly_df["release_year"].between(
                selected_years[0],
                selected_years[1]
            )
        ].copy()

        st.subheader("Yearly Release Trends")

        fig = px.line(
            trend,
            x="release_year",
            y="total_releases",
            markers=True,
            color_discrete_sequence=["#E50914"]
        )

        fig.update_layout(**PLOT_LAYOUT)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.markdown("---")

        st.subheader("Movies vs TV Shows")

        columns = [
            col for col in
            ["total_movies", "total_tv_shows"]
            if col in trend.columns
        ]

        if columns:

            fig = px.bar(
                trend,
                x="release_year",
                y=columns,
                barmode="group",
                color_discrete_sequence=["#E50914", "#777777"]
            )

            fig.update_layout(**PLOT_LAYOUT)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.markdown("---")

        if "yearly_growth" in trend.columns:

            st.subheader("Yearly Growth Analysis")

            fig = px.bar(
                trend,
                x="release_year",
                y="yearly_growth",
                color="yearly_growth",
                color_continuous_scale="Reds"
            )

            fig.update_layout(**PLOT_LAYOUT)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Historical Data Table")

        st.dataframe(
            trend,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇ Download Historical Data",
            trend.to_csv(index=False).encode("utf-8"),
            "netflix_historical_data.csv",
            "text/csv"
        )

    else:
        st.error("Historical data not found.")


# ==========================================
# PAGE 4: FUTURE FORECAST
# ==========================================

elif page == "Future Forecast":

    st.header("🔮 Future Content Forecasting")

    if forecast_df is not None:

        st.info(
            "Explore future Netflix content release estimates "
            "from three forecasting models."
        )

        forecast_columns = [
            col for col in [
                "Linear_Regression",
                "Random_Forest",
                "ARIMA",
                "Average_Forecast"
            ]
            if col in forecast_df.columns
        ]

        if "Average_Forecast" in forecast_df.columns:

            avg = forecast_df["Average_Forecast"]

            col1, col2, col3 = st.columns(3)

            with col1:
                metric_card(
                    "FORECAST PERIOD",
                    f"{len(forecast_df)} Years"
                )

            with col2:
                metric_card(
                    "AVERAGE FORECAST",
                    f"{avg.mean():,.0f}"
                )

            with col3:
                metric_card(
                    "HIGHEST FORECAST",
                    f"{avg.max():,.0f}"
                )

        st.markdown("---")

        st.subheader("Forecast Model Comparison")

        fig = go.Figure()

        for column in forecast_columns:

            fig.add_trace(
                go.Scatter(
                    x=forecast_df["Year"],
                    y=forecast_df[column],
                    mode="lines+markers",
                    name=column
                )
            )

        fig.update_layout(
            **PLOT_LAYOUT,
            xaxis_title="Year",
            yaxis_title="Estimated Releases",
            legend_title="Forecast Models"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Forecast Results")

        st.dataframe(
            forecast_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇ Download Forecast Report",
            forecast_df.to_csv(index=False).encode("utf-8"),
            "netflix_forecast_report.csv",
            "text/csv"
        )

        st.caption(
            "Forecasts are statistical estimates, not confirmed "
            "Netflix release announcements."
        )

    else:
        st.error("Forecast file not found.")


# ==========================================
# PAGE 5: MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.header("🤖 Machine Learning Model Performance")

    if evaluation_df is not None:

        st.subheader("Evaluation Metrics")

        st.dataframe(
            evaluation_df,
            use_container_width=True,
            hide_index=True
        )

        if "MAE" in evaluation_df.columns:

            best = evaluation_df.loc[
                evaluation_df["MAE"].idxmin()
            ]

            st.success(
                f"Best model based on MAE: {best['Model']} "
                f"| MAE: {best['MAE']}"
            )

            st.markdown("---")

            st.subheader("MAE Comparison")

            fig = px.bar(
                evaluation_df,
                x="Model",
                y="MAE",
                color="Model",
                text_auto=".2f",
                color_discrete_sequence=[
                    "#E50914",
                    "#777777",
                    "#444444"
                ]
            )

            fig.update_layout(**PLOT_LAYOUT)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        if "RMSE" in evaluation_df.columns:

            st.subheader("RMSE Comparison")

            fig = px.bar(
                evaluation_df,
                x="Model",
                y="RMSE",
                color="Model",
                text_auto=".2f"
            )

            fig.update_layout(**PLOT_LAYOUT)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        if "R2_Score" in evaluation_df.columns:

            st.subheader("R² Score Comparison")

            fig = px.bar(
                evaluation_df,
                x="Model",
                y="R2_Score",
                color="Model",
                text_auto=".3f"
            )

            fig.update_layout(**PLOT_LAYOUT)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.download_button(
            "⬇ Download Evaluation Report",
            evaluation_df.to_csv(index=False).encode("utf-8"),
            "netflix_model_evaluation.csv",
            "text/csv"
        )

    else:
        st.error(
            "Model evaluation file not found. Run evaluation.py first."
        )


# ==========================================
# 9. FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        <h3 style="color:#E50914;">NETFLIX CONTENT ANALYTICS</h3>
        Machine Learning | Data Analytics | Forecasting
        <br><br>
        Built with Python, Pandas, Plotly and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
