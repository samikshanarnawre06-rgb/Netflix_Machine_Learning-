
# =====================================================
# NETFLIX FUTURE CONTENT FORECASTING
# PHASE 6: FUTURE PREDICTIONS
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib

# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "output", "yearly_release_trends.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
VISUAL_DIR = os.path.join(BASE_DIR, "visualizations")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(VISUAL_DIR, exist_ok=True)

# =====================================================
# 2. LOAD HISTORICAL DATA
# =====================================================

print("\nLoading Historical Netflix Data...")

df = pd.read_csv(DATA_PATH)

df = df.sort_values("release_year").reset_index(drop=True)

# Complete missing calendar years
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

history = df["total_releases"].astype(float).tolist()

last_year = int(df["release_year"].max())

print("Historical Data Loaded!")
print("Latest Year:", last_year)

# =====================================================
# 3. LOAD TRAINED MODELS
# =====================================================

print("\nLoading Trained Models...")

lr_model = joblib.load(
    os.path.join(MODEL_DIR, "linear_regression.pkl")
)

rf_model = joblib.load(
    os.path.join(MODEL_DIR, "random_forest.pkl")
)

arima_model = joblib.load(
    os.path.join(MODEL_DIR, "arima_model.pkl")
)

print("All Models Loaded Successfully!")

# =====================================================
# 4. DEFINE FUTURE YEARS
# =====================================================

future_years = list(
    range(last_year + 1, last_year + 6)
)

# =====================================================
# 5. CREATE FUTURE FEATURES
# =====================================================

def generate_future_predictions(model, history, future_years):

    values = list(history)

    predictions = []

    first_year = int(df["release_year"].min())

    for year in future_years:

        input_data = pd.DataFrame([{
            "year_trend": year - first_year,
            "lag_1": values[-1],
            "lag_2": values[-2],
            "lag_3": values[-3],
            "rolling_mean_3": np.mean(values[-3:])
        }])

        prediction = model.predict(input_data)[0]

        prediction = max(0, prediction)

        predictions.append(prediction)

        values.append(prediction)

    return predictions

# =====================================================
# 6. LINEAR REGRESSION FORECAST
# =====================================================

print("\nGenerating Linear Regression Forecast...")

lr_forecast = generate_future_predictions(
    lr_model,
    history,
    future_years
)

# =====================================================
# 7. RANDOM FOREST FORECAST
# =====================================================

print("Generating Random Forest Forecast...")

rf_forecast = generate_future_predictions(
    rf_model,
    history,
    future_years
)

# =====================================================
# 8. ARIMA FORECAST
# =====================================================

print("Generating ARIMA Forecast...")

arima_forecast = arima_model.forecast(
    steps=5
)

arima_forecast = np.maximum(
    0,
    np.asarray(arima_forecast)
)

# =====================================================
# 9. CREATE FORECAST DATAFRAME
# =====================================================

forecast_df = pd.DataFrame({

    "Year": future_years,

    "Linear_Regression": np.round(lr_forecast),

    "Random_Forest": np.round(rf_forecast),

    "ARIMA": np.round(arima_forecast)

})

# =====================================================
# 10. CREATE ENSEMBLE PREDICTION
# =====================================================

forecast_df["Average_Forecast"] = np.round(
    forecast_df[
        [
            "Linear_Regression",
            "Random_Forest",
            "ARIMA"
        ]
    ].mean(axis=1)
)

# =====================================================
# 11. SAVE FORECAST RESULTS
# =====================================================

forecast_path = os.path.join(
    OUTPUT_DIR,
    "forecast_results.csv"
)

forecast_df.to_csv(
    forecast_path,
    index=False
)

# =====================================================
# 12. VISUALIZE FUTURE PREDICTIONS
# =====================================================

plt.figure(figsize=(13, 7))

plt.plot(
    df["release_year"],
    df["total_releases"],
    label="Historical Releases",
    marker="o"
)

plt.plot(
    future_years,
    forecast_df["Linear_Regression"],
    label="Linear Regression",
    marker="o",
    linestyle="--"
)

plt.plot(
    future_years,
    forecast_df["Random_Forest"],
    label="Random Forest",
    marker="o",
    linestyle="--"
)

plt.plot(
    future_years,
    forecast_df["ARIMA"],
    label="ARIMA",
    marker="o",
    linestyle="--"
)

plt.plot(
    future_years,
    forecast_df["Average_Forecast"],
    label="Average Forecast",
    marker="o",
    linewidth=3
)

plt.title(
    "Netflix Historical and Future Content Release Forecast"
)

plt.xlabel("Year")
plt.ylabel("Number of Releases")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    os.path.join(
        VISUAL_DIR,
        "forecast_plot.png"
    )
)

plt.show()

# =====================================================
# 13. DISPLAY RESULTS
# =====================================================

print("\n========== FUTURE FORECAST RESULTS ==========")

print(forecast_df.to_string(index=False))

print("\nForecast Saved Successfully!")
print(forecast_path)

print("\n========== PHASE 6 COMPLETED ==========")
