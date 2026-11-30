# Task 2: Feature Engineering
# Reads cleaned_traffic.csv, creates ML-ready features, saves traffic_features.csv

import logging
import sys
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def main():
    # Logging setup: show on screen AND add to pipeline.log (mode="a" keeps Task 1's log)
    logging.basicConfig(
        level=logging.DEBUG if "--debug" in sys.argv else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(module)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("part2_python/pipeline.log", mode="a")],
    )

    # Load the cleaned data from Task 1
    try:
        df = pd.read_csv("part2_python/cleaned_traffic.csv", parse_dates=["date_time"], keep_default_na=False)
    except FileNotFoundError:
        logger.error("cleaned_traffic.csv not found - run pipeline.py first", exc_info=True)
        sys.exit(1)
    logger.info("Shape BEFORE feature engineering: %d rows, %d columns", df.shape[0], df.shape[1])

    # 1. Time features
    df["hour"] = df["date_time"].dt.hour
    df["day_of_week"] = df["date_time"].dt.dayofweek          # 0 = Monday, 6 = Sunday
    df["month"] = df["date_time"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    # The holiday name is only on the midnight row, so flag the whole day
    holiday_dates = df.loc[df["holiday"] != "None", "date_time"].dt.date
    df["is_holiday"] = df["date_time"].dt.date.isin(holiday_dates).astype(int)

    # Cyclical encoding: hour 23 and hour 0 are next to each other, sin/cos shows that
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    logger.info("Added time features: hour, day_of_week, month, is_weekend, is_holiday, hour_sin, hour_cos")

    # 2. Weather features
    df["temp_c"] = df["temp"] - 273.15
    df["is_raining"] = (df["rain_1h"] > 0).astype(int)
    df["is_snowing"] = (df["snow_1h"] > 0).astype(int)
    df["is_low_visibility"] = df["weather_main"].isin(["Mist", "Fog", "Haze", "Smoke"]).astype(int)
    weather_dummies = pd.get_dummies(df["weather_main"], prefix="weather", dtype=int)   # one-hot encoding
    df = pd.concat([df, weather_dummies], axis=1)
    logger.info("Added weather features: temp_c, is_raining, is_snowing, is_low_visibility + %d one-hot weather columns",
                weather_dummies.shape[1])

    # 3. Scaled numerical features (min-max scaling to 0-1)
    for col in ["temp", "clouds_all", "rain_1h"]:
        col_min, col_max = df[col].min(), df[col].max()
        df[col + "_scaled"] = (df[col] - col_min) / (col_max - col_min)
        logger.debug("Scaling %s: min = %.2f, max = %.2f", col, col_min, col_max)
    logger.info("Added scaled features: temp_scaled, clouds_all_scaled, rain_1h_scaled")

    # 4. Congestion category from traffic_volume quartiles (data-driven)
    #    Low <= Q1 < Medium <= Q2 < High <= Q3 < Severe
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.5, 0.75])
    logger.debug("Congestion thresholds: Q1 = %.0f, Q2 = %.0f, Q3 = %.0f", q1, q2, q3)
    df["congestion_category"] = pd.cut(
        df["traffic_volume"],
        bins=[-1, q1, q2, q3, df["traffic_volume"].max()],
        labels=["Low", "Medium", "High", "Severe"],
    )
    logger.info("Added congestion_category (Low/Medium/High/Severe) using traffic volume quartiles")

    # Save
    df.to_csv("part2_python/traffic_features.csv", index=False)
    logger.info("Shape AFTER feature engineering: %d rows, %d columns", df.shape[0], df.shape[1])
    logger.info("Saved features to part2_python/traffic_features.csv")


if __name__ == "__main__":
    main()