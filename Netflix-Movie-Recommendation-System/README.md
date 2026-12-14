
# 🎬 Netflix Content Recommendation System

## 📌 Project Overview

The Netflix Content Recommendation System is a Machine Learning project that recommends similar movies and TV shows based on the content information of a selected title.

The system uses Natural Language Processing (NLP), TF-IDF Vectorization, and Cosine Similarity to identify content with similar characteristics.

It also provides an interactive analytics dashboard built using Streamlit to explore Netflix content and visualize important dataset insights.

## 🎯 Project Objectives

- Build a content-based recommendation system.
- Recommend similar movies and TV shows.
- Analyze Netflix content data.
- Explore content distribution and release trends.
- Develop an interactive web application.

## ✨ Key Features

### 1. Dashboard Overview
- Total Netflix titles.
- Movie and TV show statistics.
- Content type distribution.
- Release year analysis.
- Top 10 content genres.
- Recently added content.

### 2. Recommendation System
- Search and select a Netflix title.
- Generate similar content recommendations.
- Display recommendation similarity scores.
- View movie descriptions, genres and release years.

### 3. Dataset Explorer
- Search Netflix titles.
- Filter movies and TV shows.
- View dataset records.
- Download filtered dataset as CSV.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data Cleaning and Manipulation |
| NumPy | Numerical Operations |
| Scikit-learn | Machine Learning |
| TF-IDF | Text Feature Extraction |
| Cosine Similarity | Content Similarity |
| Streamlit | Web Application |
| Plotly / Matplotlib | Data Visualization |
| Joblib | Model Saving and Loading |

## 🧠 Machine Learning Workflow

1. Load the Netflix dataset.
2. Perform data cleaning.
3. Handle missing values.
4. Remove duplicate records.
5. Combine relevant content features.
6. Apply TF-IDF Vectorization.
7. Calculate Cosine Similarity.
8. Generate similar content recommendations.
9. Build an interactive Streamlit application.

## 📂 Project Structure

```text
Netflix-Recommendation-System/
│
├── dataset/
│   └── netflix_titles.csv
│
├── src/
│   ├── data_preprocessing.py
│   ├── recommendation_model.py
│   └── recommend.py
│
├── model/
│   ├── tfidf_vectorizer.pkl
│   ├── similarity_matrix.pkl
│   └── movie_titles.csv
│
├── output/
│   └── netflix_cleaned.csv
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open Project Folder

```bash
cd Netflix-Recommendation-System
```

### Step 3: Create Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate Virtual Environment

For Windows PowerShell:

```bash
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, use:

```bash
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### Step 5: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 6: Prepare the Dataset

Place your Netflix dataset inside the dataset folder.

Dataset filename:

```text
netflix_titles.csv
```

### Step 7: Run Data Preprocessing

```bash
python src/data_preprocessing.py
```

### Step 8: Train Recommendation Model

```bash
python src/recommendation_model.py
```

### Step 9: Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## 📊 Recommendation Algorithm

### TF-IDF Vectorization

TF-IDF converts text information into numerical feature vectors.

### Cosine Similarity

Cosine Similarity measures how similar two content feature vectors are.

The system ranks Netflix titles based on their similarity scores and returns the most similar titles.

## 📈 Expected Output

- Interactive Netflix Analytics Dashboard.
- Content distribution charts.
- Movie and TV show recommendations.
- Similarity scores.
- Searchable Netflix dataset.

## 🚀 Future Improvements

- Add movie poster images.
- Integrate a movie details API.
- Improve recommendation accuracy.
- Add user-based recommendations.
- Deploy the application online.

## 👩‍💻 Author

**Samiksha Narnaware**

Machine Learning Internship Project

**Technologies:** Python | Machine Learning | NLP | Streamlit

---

⭐ If you find this project useful, consider giving it a star on GitHub.
