
import pandas as pd
from pathlib import Path

# --------------------------------
# 1. Project paths
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "output" / "netflix_cleaned.csv"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

# --------------------------------
# 2. Load dataset
# --------------------------------

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        "Cleaned dataset not found. "
        "Run data_preprocessing.py first."
    )

df = pd.read_csv(INPUT_PATH)

# Standardize column names
df.columns = (
    df.columns.astype(str)
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

insights = []

# --------------------------------
# 3. Dataset overview
# --------------------------------

total_titles = len(df)

insights.append("NETFLIX BUSINESS INSIGHTS REPORT")
insights.append("=" * 40)
insights.append(f"Total titles analyzed: {total_titles}")

# --------------------------------
# 4. Content type analysis
# --------------------------------

if "type" in df.columns:

    content_type = (
        df["type"]
        .fillna("Unknown")
        .value_counts()
    )

    insights.append("\nCONTENT TYPE ANALYSIS")

    for name, count in content_type.items():

        percentage = (
            count / total_titles * 100
            if total_titles > 0 else 0
        )

        insights.append(
            f"{name}: {count} titles ({percentage:.2f}%)"
        )

    if len(content_type) > 0:
        most_common = content_type.idxmax()

        insights.append(
            f"Business insight: {most_common} "
            "is the most common content type."
        )

# --------------------------------
# 5. Genre analysis
# --------------------------------

if "listed_in" in df.columns:

    genres = (
        df["listed_in"]
        .dropna()
        .str.split(",")
        .explode()
        .str.strip()
    )

    genres = genres[
        (genres != "") &
        (genres.str.lower() != "unknown")
    ]

    genre_counts = genres.value_counts()

    if not genre_counts.empty:

        insights.append("\nTOP 10 GENRES")

        for genre, count in genre_counts.head(10).items():
            insights.append(f"{genre}: {count} titles")

        top_genre = genre_counts.idxmax()

        insights.append(
            f"Business insight: {top_genre} "
            "is the most represented genre."
        )

        genre_counts.head(10).rename_axis(
            "Genre"
        ).reset_index(
            name="Title Count"
        ).to_csv(
            OUTPUT_DIR / "top_genres.csv",
            index=False
        )

# --------------------------------
# 6. Country analysis
# --------------------------------

if "country" in df.columns:

    countries = (
        df["country"]
        .dropna()
        .str.split(",")
        .explode()
        .str.strip()
    )

    countries = countries[
        (countries != "") &
        (countries.str.lower() != "unknown")
    ]

    country_counts = countries.value_counts()

    if not country_counts.empty:

        insights.append("\nTOP 10 COUNTRIES")

        for country, count in country_counts.head(10).items():
            insights.append(f"{country}: {count} titles")

        top_country = country_counts.idxmax()

        insights.append(
            f"Business insight: {top_country} "
            "has the highest number of titles."
        )

        country_counts.head(10).rename_axis(
            "Country"
        ).reset_index(
            name="Title Count"
        ).to_csv(
            OUTPUT_DIR / "top_countries.csv",
            index=False
        )

# --------------------------------
# 7. Release year analysis
# --------------------------------

if "release_year" in df.columns:

    release_year = pd.to_numeric(
        df["release_year"],
        errors="coerce"
    ).dropna()

    if not release_year.empty:

        year_counts = (
            release_year.astype(int)
            .value_counts()
            .sort_index()
        )

        insights.append("\nRELEASE YEAR ANALYSIS")

        insights.append(
            f"Oldest release year: {int(release_year.min())}"
        )

        insights.append(
            f"Newest release year: {int(release_year.max())}"
        )

        recent_years = year_counts.tail(5)

        insights.append(
            "\nContent released in the most recent "
            "five release years:"
        )

        for year, count in recent_years.items():
            insights.append(f"{year}: {count} titles")

        peak_year = year_counts.idxmax()

        insights.append(
            f"Business insight: {peak_year} "
            "has the highest number of titles "
            "in this dataset."
        )

# --------------------------------
# 8. Movie duration analysis
# --------------------------------

if "duration" in df.columns:

    movie_duration = df.loc[
        df.get(
            "type",
            pd.Series("", index=df.index)
        ).astype(str).str.lower().eq("movie"),
        "duration"
    ]

    minutes = pd.to_numeric(
        movie_duration.astype(str).str.extract(
            r"(\d+)"
        )[0],
        errors="coerce"
    ).dropna()

    if not minutes.empty:

        insights.append("\nMOVIE DURATION ANALYSIS")

        insights.append(
            f"Average movie duration: "
            f"{minutes.mean():.1f} minutes"
        )

        insights.append(
            f"Shortest movie: {minutes.min():.0f} minutes"
        )

        insights.append(
            f"Longest movie: {minutes.max():.0f} minutes"
        )

# --------------------------------
# 9. Business recommendations
# --------------------------------

insights.append("\nBUSINESS RECOMMENDATIONS")

insights.append(
    "1. Review the most represented genres "
    "when planning content acquisition."
)

insights.append(
    "2. Analyze country-level content patterns "
    "to identify potential regional opportunities."
)

insights.append(
    "3. Compare release-year trends with "
    "content addition dates before making "
    "future investment decisions."
)

insights.append(
    "4. Use audience engagement and viewing "
    "data to validate these content patterns."
)

insights.append(
    "\nNote: These are descriptive insights "
    "based on the available dataset. "
    "They do not measure actual viewership, "
    "profitability, or audience demand."
)

# --------------------------------
# 10. Save automated report
# --------------------------------

REPORT_PATH = OUTPUT_DIR / "automated_business_insights.txt"

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    file.write("\n".join(insights))

print("\n========== AUTOMATED BUSINESS INSIGHTS ==========")

for line in insights:
    print(line)

print("\nReport saved:", REPORT_PATH)
print("\nAUTOMATED INSIGHTS COMPLETED!")
