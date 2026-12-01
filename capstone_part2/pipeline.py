# Task 1: Data Pipeline Construction
# Loads, checks and cleans the raw traffic data, then saves cleaned_traffic.csv

import logging
import sys
import pandas as pd

logger = logging.getLogger(__name__)


def load_data(path):
    try:
        df = pd.read_csv(path, keep_default_na=False)
    except FileNotFoundError:
        logger.error("File not found: %s", path, exc_info=True)
        sys.exit(1)
    logger.info("Loaded data: %d rows, %d columns", df.shape[0], df.shape[1])
    return df


def main():
    # Logging setup: show on screen AND save to pipeline.log
    logging.basicConfig(
        level=logging.DEBUG if "--debug" in sys.argv else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(module)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("capstone_part2/pipeline.log", mode="w")],
    )

    # 1. Load
    df = load_data("data/Metro_Interstate_Traffic_Volume.csv")

    # 2. Check columns
    expected = ["holiday", "temp", "rain_1h", "snow_1h", "clouds_all",
                "weather_main", "weather_description", "date_time", "traffic_volume"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        logger.error("Missing columns: %s", missing)
        sys.exit(1)
    logger.info("All expected columns found")

    # 3. Fix inconsistent text (e.g. 'Sky is Clear' vs 'sky is clear')
    df["weather_description"] = df["weather_description"].str.lower()
    logger.warning("Changed weather_description to lower case to fix inconsistent capitals")

    # 4. Convert date_time to real dates
    df["date_time"] = pd.to_datetime(df["date_time"])
    logger.info("Converted date_time to datetime")

    # 5. Remove duplicates
    before = len(df)
    df = df.drop_duplicates(subset="date_time")
    logger.warning("Dropped %d duplicate rows (same hour recorded more than once)", before - len(df))

    # 6. Fix impossible values with the median of that month
    df["month"] = df["date_time"].dt.month
    bad_temp = df["temp"] == 0          # 0 Kelvin is impossible
    bad_rain = df["rain_1h"] > 100      # over 100 mm of rain in an hour is impossible
    for month in range(1, 13):
        in_month = df["month"] == month
        temp_median = df.loc[in_month & ~bad_temp, "temp"].median()
        rain_median = df.loc[in_month & ~bad_rain, "rain_1h"].median()
        df.loc[in_month & bad_temp, "temp"] = temp_median
        df.loc[in_month & bad_rain, "rain_1h"] = rain_median
        logger.debug("Month %d: temp median %.2f, rain median %.2f", month, temp_median, rain_median)
    logger.warning("Replaced %d impossible temp values with the monthly median", bad_temp.sum())
    logger.warning("Replaced %d impossible rain_1h values with the monthly median", bad_rain.sum())
    df = df.drop(columns="month")

    # 7. Save
    df.to_csv("capstone_part2/cleaned_traffic.csv", index=False)
    logger.info("Saved cleaned data: %d rows, %d columns", df.shape[0], df.shape[1])


if __name__ == "__main__":
    main()