
# =====================================================
# NETFLIX FUTURE CONTENT FORECASTING
# PHASE 5: MACHINE LEARNING MODEL BUILDING
# =====================================================

import pandas as pd
import numpy as np
import os
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from statsmodels.tsa.arima.model import ARIMA

# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_PATH = os.path.join(
    BASE_DIR, "output", "yearly_release_trends.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# =====================================================
# 2. LOAD DATASET
# =====================================================

print("\nLoading Netflix Yearly Dataset...")

df = pd.read_csv(INPUT_PATH)

df = df.sort_values("release_year").reset_index(drop=True)

# Fill any missing calendar years with zero releases
years = np.arange(
    int(df["release_year"].min()),
    int(df["release_year"].max()) + 1
)

df = (
    df.set_index("release_year")
    .reindex(years, fill_value=0)
    .rename_axis("release_year")
    .reset_index()
)

df["total_releases"] = df["total_releases"].astype(int)

print("Dataset Loaded Successfully!")
print(df.head())

# =====================================================
# 3. FEATURE ENGINEERING
# =====================================================

df["year_trend"] = (
    df["release_year"] - df["release_year"].min()
)

df["lag_1"] = df["total_releases"].shift(1)
df["lag_2"] = df["total_releases"].shift(2)
df["lag_3"] = df["total_releases"].shift(3)

df["rolling_mean_3"] = (
    df["total_releases"]
    .shift(1)
    .rolling(window=3)
    .mean()
)

df = df.dropna().reset_index(drop=True)

features = [
    "year_trend",
    "lag_1",
    "lag_2",
    "lag_3",
    "rolling_mean_3"
]

X = df[features]
y = df["total_releases"]

# =====================================================
# 4. CHRONOLOGICAL TRAIN TEST SPLIT
# =====================================================

test_size = 5

if len(df) <= test_size:
    raise ValueError(
        "Not enough yearly records. Need more than 5 "
        "years after feature engineering."
    )

split_index = len(df) - test_size

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

print("\nTesting Years:")
print(df["release_year"].iloc[split_index:].tolist())

# =====================================================
# 5. FUNCTION FOR RECURSIVE PREDICTION
# =====================================================

def recursive_forecast(model, history, future_years):

    predictions = []

    history = list(history)

    first_year = int(df["release_year"].min())

    for year in future_years:

        features = pd.DataFrame([{
            "year_trend": int(year) - first_year,
            "lag_1": history[-1],
            "lag_2": history[-2],
            "lag_3": history[-3],
            "rolling_mean_3": np.mean(history[-3:])
        }])

        prediction = model.predict(features)[0]

        prediction = max(0, prediction)

        predictions.append(prediction)

        history.append(prediction)

    return predictions

# =====================================================
# 6. LINEAR REGRESSION MODEL
# =====================================================

print("\nTraining Linear Regression...")

lr_model = LinearRegression()

lr_model.fit(X_train, y_train)

lr_predictions = recursive_forecast(
    lr_model,
    y.iloc[:split_index],
    df["release_year"].iloc[split_index:].tolist()
)

joblib.dump(
    lr_model,
    os.path.join(MODEL_DIR, "linear_regression.pkl")
)

print("Linear Regression Completed!")

# =====================================================
# 7. RANDOM FOREST MODEL
# =====================================================

print("\nTraining Random Forest...")

rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=5,
    random_state=42,
    min_samples_leaf=2
)

rf_model.fit(X_train, y_train)

rf_predictions = recursive_forecast(
    rf_model,
    y.iloc[:split_index],
    df["release_year"].iloc[split_index:].tolist()
)

joblib.dump(
    rf_model,
    os.path.join(MODEL_DIR, "random_forest.pkl")
)

print("Random Forest Completed!")

# =====================================================
# 8. ARIMA MODEL
# =====================================================

print("\nTraining ARIMA...")

arima_model = ARIMA(
    y_train.astype(float),
    order=(1, 1, 1)
)

arima_fitted = arima_model.fit()

arima_predictions = arima_fitted.forecast(
    steps=test_size
)

arima_predictions = np.maximum(
    0,
    np.asarray(arima_predictions)
)

joblib.dump(
    arima_fitted,
    os.path.join(MODEL_DIR, "arima_model.pkl")
)

print("ARIMA Completed!")

# =====================================================
# 9. MODEL EVALUATION FUNCTION
# =====================================================

def evaluate_model(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2_Score": r2
    }

# =====================================================
# 10. COMPARE ALL MODELS
# =====================================================

results = []

models = {
    "Linear Regression": lr_predictions,
    "Random Forest": rf_predictions,
    "ARIMA": arima_predictions
}

for model_name, predictions in models.items():

    scores = evaluate_model(
        y_test,
        predictions
    )

    results.append({
        "Model": model_name,
        **scores
    })

evaluation_df = pd.DataFrame(results)

evaluation_df = evaluation_df.sort_values(
    "MAE"
).reset_index(drop=True)

print("\n========== MODEL COMPARISON ==========")

print(evaluation_df.to_string(index=False))

# =====================================================
# 11. SAVE EVALUATION RESULTS
# =====================================================

evaluation_df.to_csv(
    os.path.join(OUTPUT_DIR, "model_evaluation.csv"),
    index=False
)

# =====================================================
# 12. SAVE TEST PREDICTIONS
# =====================================================

comparison_df = pd.DataFrame({
    "Year": df["release_year"].iloc[split_index:].values,
    "Actual": y_test.values,
    "Linear_Regression": lr_predictions,
    "Random_Forest": rf_predictions,
    "ARIMA": arima_predictions
})

comparison_df.to_csv(
    os.path.join(OUTPUT_DIR, "test_predictions.csv"),
    index=False
)

# =====================================================
# 13. FINAL OUTPUT
# =====================================================

print("\n========== MODEL BUILDING COMPLETED ==========")

print("\nBest Model Based on MAE:")
print(evaluation_df.iloc[0]["Model"])

print("\nEvaluation File Saved:")
print("output/model_evaluation.csv")

print("\nTest Predictions Saved:")
print("output/test_predictions.csv")

print("\nTrained Models Saved in:")
print(MODEL_DIR)
