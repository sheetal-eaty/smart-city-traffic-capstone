# Part 3 - Task 6.3: Deployment mock-up (FastAPI)
import logging
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(module)s | %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("capstone_part3/part3.log", mode="a")],
)

FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "is_holiday",
            "temp_scaled", "clouds_all_scaled", "is_raining",
            "weather_Clear", "weather_Clouds", "weather_Drizzle", "weather_Fog", "weather_Haze",
            "weather_Mist", "weather_Rain", "weather_Smoke", "weather_Snow", "weather_Squall",
            "weather_Thunderstorm"]
WEATHER_TYPES = [f.replace("weather_", "") for f in FEATURES if f.startswith("weather_")]

model = joblib.load("capstone_part3/models/regression_GradientBoostingRegressor.joblib")
data = pd.read_csv("capstone_part3/ml_dataset.csv")
TEMP_MIN, TEMP_MAX = data["temp"].min(), data["temp"].max()   # same scaling as Part 2
logger.info("API started: loaded regression_GradientBoostingRegressor model")

app = FastAPI(title="Traffic Volume Prediction API")


class TrafficInput(BaseModel):
    hour: int                # 0-23
    day_of_week: int         # 0 = Monday ... 6 = Sunday
    is_holiday: int = 0      # 1 if public holiday
    temp_celsius: float      # temperature in degrees C
    clouds_percent: float    # cloud cover 0-100
    weather: str             # e.g. "Clear", "Clouds", "Rain", "Snow"
    rain_mm: float = 0.0     # rain in the last hour


@app.post("/predict")
def predict(x: TrafficInput):
    logger.info("Prediction request: %s", x.model_dump())
    weather = x.weather.title()
    if weather not in WEATHER_TYPES or not 0 <= x.hour <= 23 or not 0 <= x.day_of_week <= 6:
        logger.error("Invalid input: %s", x.model_dump())
        raise HTTPException(status_code=400, detail=f"Check hour (0-23), day_of_week (0-6) and weather {WEATHER_TYPES}")

    row = {
        "hour_sin": np.sin(2 * np.pi * x.hour / 24), "hour_cos": np.cos(2 * np.pi * x.hour / 24),
        "dow_sin": np.sin(2 * np.pi * x.day_of_week / 7), "dow_cos": np.cos(2 * np.pi * x.day_of_week / 7),
        "is_weekend": int(x.day_of_week >= 5), "is_holiday": x.is_holiday,
        "temp_scaled": (x.temp_celsius + 273.15 - TEMP_MIN) / (TEMP_MAX - TEMP_MIN),
        "clouds_all_scaled": x.clouds_percent / 100, "is_raining": int(x.rain_mm > 0),
    }
    for w in WEATHER_TYPES:
        row[f"weather_{w}"] = int(w == weather)

    prediction = float(model.predict(pd.DataFrame([row])[FEATURES])[0])
    logger.info("Predicted traffic volume: %.0f vehicles/hour", prediction)
    return {"predicted_traffic_volume": round(prediction), "model": "GradientBoostingRegressor v1"}