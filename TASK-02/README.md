
# 🎬 Netflix Content Type Prediction

## 📌 Project Overview

Netflix Content Type Prediction is a Machine Learning project that predicts whether a Netflix title belongs to the **Movie** category or **TV Show** category based on its available content information.

The project uses historical Netflix data to understand patterns and build a classification model that can predict the content type.

An interactive Streamlit application is developed to allow users to explore the dataset and make predictions.

## 🎯 Project Objectives

- Analyze Netflix content data.
- Perform data cleaning and preprocessing.
- Understand important features affecting content type.
- Build a Machine Learning classification model.
- Predict whether a title is a Movie or TV Show.
- Evaluate model performance using classification metrics.
- Develop an interactive web application.

## ✨ Key Features

### 1. Data Analysis
- Dataset overview.
- Movie and TV Show distribution.
- Missing value analysis.
- Content release year analysis.
- Rating and duration analysis.

### 2. Data Preprocessing
- Remove duplicate records.
- Handle missing values.
- Encode categorical variables.
- Prepare features for Machine Learning.

### 3. Machine Learning Prediction
- Predict Movie or TV Show.
- Classification model training.
- Model evaluation.
- Prediction results.

### 4. Interactive Dashboard
- User-friendly Streamlit interface.
- Dataset statistics.
- Data visualizations.
- Content type prediction.
- Prediction results.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data Cleaning |
| NumPy | Numerical Operations |
| Matplotlib | Data Visualization |
| Seaborn | Statistical Visualization |
| Scikit-learn | Machine Learning |
| Streamlit | Web Application |
| Joblib | Model Saving and Loading |

## 🧠 Machine Learning Workflow

1. Load Netflix dataset.
2. Perform Exploratory Data Analysis (EDA).
3. Handle missing values.
4. Remove duplicate records.
5. Perform feature selection.
6. Encode categorical variables.
7. Split data into training and testing sets.
8. Train classification model.
9. Evaluate model performance.
10. Save trained model.
11. Develop Streamlit prediction application.

## 📂 Project Structure

```text
netflix_content_prediction/
│
├── dataset/
│   └── netflix_titles.csv
│
├── src/
│   ├── data_preprocessing.py
│   ├── model_training.py
│   └── prediction.py
│
├── model/
│   └── content_prediction_model.pkl
│
├── output/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### Step 1: Clone Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open Project Folder

```bash
cd netflix_content_prediction
```

### Step 3: Create Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate Virtual Environment

For Windows:

```bash
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution:

```bash
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### Step 5: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 6: Prepare Dataset

Place the Netflix dataset inside the dataset folder.

```text
dataset/netflix_titles.csv
```

### Step 7: Run Data Preprocessing

```bash
python src/data_preprocessing.py
```

### Step 8: Train Machine Learning Model

```bash
python src/model_training.py
```

### Step 9: Run Streamlit Application

```bash
python -m streamlit run app.py
```

The application will open in your default web browser.

## 🤖 Machine Learning Model

This project uses a classification approach to predict Netflix content type.

**Target Variable:**
- Movie
- TV Show

**Possible Input Features:**
- Release Year
- Duration
- Rating
- Country
- Genre
- Director
- Cast

The exact features depend on the preprocessing and training pipeline.

## 📊 Model Evaluation

The classification model can be evaluated using:

- Accuracy Score
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

Actual model performance should be reported after training and testing.

## 📈 Expected Output

The application displays:

- Netflix dataset analysis.
- Movie and TV Show statistics.
- Data visualizations.
- Predicted content type.
- Model evaluation results.

## 🚀 Future Improvements

- Experiment with multiple classification algorithms.
- Improve prediction accuracy.
- Add more relevant features.
- Perform hyperparameter tuning.
- Deploy the application online.

## 👩‍💻 Author

**Samiksha Narnaware**

Machine Learning Internship Project

**Skills:** Python | Data Analysis | Machine Learning | Classification | Streamlit

---

⭐ If you find this project useful, consider giving it a star on GitHub.
