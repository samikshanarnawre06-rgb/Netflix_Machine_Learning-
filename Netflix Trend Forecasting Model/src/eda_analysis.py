
# =====================================================
# NETFLIX FUTURE CONTENT FORECASTING
# PHASE 4: EXPLORATORY DATA ANALYSIS
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FEATURE_PATH = os.path.join(
    BASE_DIR, "output", "netflix_time_features.csv"
)

CLEANED_PATH = os.path.join(
    BASE_DIR, "output", "netflix_cleaned.csv"
)

VISUAL_DIR = os.path.join(BASE_DIR, "visualizations")

os.makedirs(VISUAL_DIR, exist_ok=True)

sns.set_theme(style="darkgrid")

# =====================================================
# 2. LOAD DATASETS
# =====================================================

yearly = pd.read_csv(FEATURE_PATH)
cleaned = pd.read_csv(CLEANED_PATH)

print("\nNetflix Dataset Loaded Successfully!")

# =====================================================
# 3. HISTORICAL RELEASE TREND
# =====================================================

plt.figure(figsize=(12, 6))

plt.plot(
    yearly["release_year"],
    yearly["total_releases"],
    marker="o"
)

plt.title("Netflix Historical Content Release Trends")
plt.xlabel("Release Year")
plt.ylabel("Total Releases")
plt.tight_layout()

plt.savefig(
    os.path.join(VISUAL_DIR, "yearly_trend.png")
)

plt.show()

# =====================================================
# 4. TOP 10 CONTENT RELEASE YEARS
# =====================================================

top_years = yearly.nlargest(
    10, "total_releases"
)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=top_years,
    x="release_year",
    y="total_releases"
)

plt.title("Top 10 Years with Highest Netflix Releases")
plt.xlabel("Release Year")
plt.ylabel("Total Releases")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    os.path.join(VISUAL_DIR, "top_release_years.png")
)

plt.show()

# =====================================================
# 5. MOVIES VS TV SHOWS
# =====================================================

plt.figure(figsize=(12, 6))

plt.plot(
    yearly["release_year"],
    yearly["total_movies"],
    label="Movies",
    marker="o"
)

plt.plot(
    yearly["release_year"],
    yearly["total_tv_shows"],
    label="TV Shows",
    marker="o"
)

plt.title("Movies vs TV Shows Release Trends")
plt.xlabel("Release Year")
plt.ylabel("Total Releases")
plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(VISUAL_DIR, "movies_vs_tvshows.png")
)

plt.show()

# =====================================================
# 6. YEARLY GROWTH ANALYSIS
# =====================================================

plt.figure(figsize=(12, 6))

sns.barplot(
    data=yearly,
    x="release_year",
    y="yearly_growth"
)

plt.title("Netflix Yearly Release Growth Rate")
plt.xlabel("Release Year")
plt.ylabel("Growth Rate (%)")
plt.xticks(rotation=90)

plt.tight_layout()

plt.savefig(
    os.path.join(VISUAL_DIR, "yearly_growth.png")
)

plt.show()

# =====================================================
# 7. ROLLING AVERAGE ANALYSIS
# =====================================================

plt.figure(figsize=(12, 6))

plt.plot(
    yearly["release_year"],
    yearly["total_releases"],
    label="Actual Releases"
)

plt.plot(
    yearly["release_year"],
    yearly["rolling_mean_3"],
    label="3-Year Rolling Average"
)

plt.title("Netflix Release Trend with Rolling Average")
plt.xlabel("Release Year")
plt.ylabel("Total Releases")
plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(VISUAL_DIR, "rolling_average.png")
)

plt.show()

# =====================================================
# 8. CONTENT TYPE DISTRIBUTION
# =====================================================

content_type = cleaned["type"].value_counts()

plt.figure(figsize=(7, 7))

plt.pie(
    content_type,
    labels=content_type.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Netflix Content Type Distribution")

plt.tight_layout()

plt.savefig(
    os.path.join(VISUAL_DIR, "content_distribution.png")
)

plt.show()

# =====================================================
# 9. STATISTICAL ANALYSIS
# =====================================================

print("\n========== HISTORICAL ANALYSIS ==========")

print("\nTotal Releases:")
print(yearly["total_releases"].sum())

print("\nAverage Yearly Releases:")
print(yearly["total_releases"].mean())

print("\nMaximum Releases in a Year:")
print(yearly["total_releases"].max())

max_year = yearly.loc[
    yearly["total_releases"].idxmax(),
    "release_year"
]

print("\nHighest Release Year:")
print(max_year)

print("\nMinimum Releases in a Year:")
print(yearly["total_releases"].min())

print("\nAverage Yearly Growth:")
print(yearly["yearly_growth"].mean())

# =====================================================
# 10. FINAL OUTPUT
# =====================================================

print("\n========== EDA COMPLETED ==========")

print("\nVisualizations Saved In:")
print(VISUAL_DIR)

print("\nGenerated Files:")
print(os.listdir(VISUAL_DIR))
