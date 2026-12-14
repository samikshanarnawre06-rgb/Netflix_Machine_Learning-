# Netflix Future Content Release Forecasting

## 1. Project Overview

The Netflix Future Content Release Forecasting project uses historical Netflix titles data to analyze content release trends and forecast future trends using Machine Learning techniques.

The project focuses on understanding historical content patterns, identifying yearly trends, building predictive models, and generating future forecasts.

An interactive Streamlit dashboard is also developed to visualize historical trends, future predictions, and model performance.

## 2. Project Objectives

- Analyze historical Netflix content release trends.
- Perform data cleaning and preprocessing.
- Create time-based features for forecasting.
- Build and compare Machine Learning models.
- Forecast future content release trends.
- Evaluate model performance using regression metrics.
- Develop an interactive dashboard for data visualization.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Plotly | Interactive charts |
| Scikit-learn | Machine Learning |
| Statsmodels | ARIMA forecasting |
| Streamlit | Interactive dashboard |
| VS Code | Development environment |

## 4. Project Workflow

### Step 1: Data Collection
- Used the Netflix titles dataset.
- Loaded historical movie and TV show information.

### Step 2: Data Preprocessing
- Handled missing values.
- Removed duplicate records.
- Selected relevant columns.
- Converted release years into numeric format.
- Aggregated content by release year.

### Step 3: Feature Engineering
Created time-based features:

- Year Trend
- Lag 1
- Lag 2
- Lag 3
- Rolling Mean (3 Years)
- Rolling Mean (5 Years)
- Growth Rate

### Step 4: Exploratory Data Analysis (EDA)
Analyzed:
- Yearly content release trends.
- Movies vs TV shows.
- Top release years.
- Yearly growth patterns.
- Rolling average trends.
- Content distribution.

### Step 5: Machine Learning Model Development

The following forecasting models were implemented:

1. Linear Regression
2. Random Forest Regressor
3. ARIMA

### Step 6: Model Evaluation

Model performance is evaluated using:

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² Score

### Step 7: Future Forecasting

The trained models generate forecasts for the next five years after the latest year in the dataset.

The project also calculates an average forecast from the three models.

### Step 8: Interactive Dashboard

A Streamlit dashboard provides:

- Executive Overview
- Dataset Explorer
- Historical Analysis
- Future Forecast
- Model Performance

## 5. Project Structure

```text
Netflix_future _Forcasting_05/
│
├── app.py
├── README.md
├── requirements.txt
│
├── dataset/
│   └── netflix_titles.csv
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── eda_analysis.py
│   ├── train_model.py
│   ├── forecasting.py
│   └── evaluation.py
│
├── output/
│   ├── netflix_cleaned.csv
│   ├── yearly_release_trends.csv
│   ├── netflix_time_features.csv
│   ├── model_evaluation.csv
│   ├── model_evaluation_detailed.csv
│   ├── test_predictions.csv
│   └── forecast_results.csv
│
├── models/
│   ├── linear_regression.pkl
│   ├── random_forest.pkl
│   └── arima_model.pkl
│
├── visualizations/
│
└── venv/
```

## 6. How to Run the Project

### Step 1: Open the project folder

Open the project in VS Code.

### Step 2: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 3: Run data preprocessing

```bash
python src/data_preprocessing.py
```

### Step 4: Run feature engineering

```bash
python src/feature_engineering.py
```

### Step 5: Run EDA

```bash
python src/eda_analysis.py
```

### Step 6: Train Machine Learning models

```bash
python src/train_model.py
```

### Step 7: Generate future forecasts

```bash
python src/forecasting.py
```

### Step 8: Evaluate models

```bash
python src/evaluation.py
```

### Step 9: Launch the Streamlit dashboard

```bash
python -m streamlit run app.py
```

**Note:** Run these commands from the main project folder with your virtual environment activated. If using the project's Python executable directly, replace `python` with `.\venv\Scripts\python.exe`.

## 7. Model Evaluation Metrics

| Metric | Description |
|---|---|
| MAE | Measures average absolute prediction error |
| RMSE | Measures prediction error while penalizing larger errors |
| R² Score | Measures how well the model explains variation in the target |

The model with the lowest MAE can be considered the best among the evaluated models for this test period. Actual performance should be confirmed using the generated evaluation results.

## 8. Key Features

- Historical Trend Analysis
- Time-Based Feature Engineering
- Predictive Modeling
- Future Trend Forecasting
- Model Performance Comparison
- Interactive Data Visualization
- Downloadable Dashboard Data

## 9. Expected Outcome

The project aims to identify historical Netflix content release patterns and estimate possible future trends using forecasting models.

The dashboard makes the analysis and predictions easier to understand through interactive charts, KPIs, and visual comparisons.

## 10. Limitations

- Forecasts are estimates based on historical dataset patterns, not confirmed Netflix release plans.
- The dataset may not represent every Netflix title or actual release schedule.
- Forecast accuracy depends on the quality and time coverage of the available data.
- Model performance should be interpreted using the test results.

## 11. Conclusion

This project demonstrates an end-to-end Data Analytics and Machine Learning workflow, including data preprocessing, exploratory data analysis, feature engineering, time-series forecasting, model evaluation, and interactive dashboard development.

It provides practical experience in Python, Predictive Analytics, Time Series Forecasting, and Data Visualization.

---

**Project Name:** Netflix Future Content Release Forecasting  
**Domain:** Data Analytics and Machine Learning  
**Tools:** Python, Pandas, Scikit-learn, ARIMA, Plotly, Streamlit