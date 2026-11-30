# Task 3: Visualisation
# Reads traffic_features.csv and saves 3 charts to the figures folder

import logging
import sys
import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)


def main():
    # Logging setup: show on screen AND add to pipeline.log
    logging.basicConfig(
        level=logging.DEBUG if "--debug" in sys.argv else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(module)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("part2_python/pipeline.log", mode="a")],
    )

    # Load the features from Task 2
    try:
        df = pd.read_csv("part2_python/traffic_features.csv")
    except FileNotFoundError:
        logger.error("traffic_features.csv not found - run feature_engineering.py first", exc_info=True)
        sys.exit(1)
    logger.info("Loaded features: %d rows, %d columns", df.shape[0], df.shape[1])

    # Chart 1: Average traffic by hour, weekdays vs weekends
    weekday = df[df["is_weekend"] == 0].groupby("hour")["traffic_volume"].mean()
    weekend = df[df["is_weekend"] == 1].groupby("hour")["traffic_volume"].mean()
    plt.figure(figsize=(10, 5))
    plt.plot(weekday.index, weekday.values, marker="o", label="Weekday")
    plt.plot(weekend.index, weekend.values, marker="o", label="Weekend")
    plt.title("Average Traffic Volume by Hour: Weekday vs Weekend")
    plt.xlabel("Hour of day")
    plt.ylabel("Average traffic volume (vehicles/hour)")
    plt.xticks(range(24))
    plt.legend()
    plt.grid(alpha=0.3)
    path = "part2_python/figures/1_traffic_by_hour.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved figure: %s", path)

    # Chart 2: Average traffic by weather condition
    by_weather = df.groupby("weather_main")["traffic_volume"].mean().sort_values()
    plt.figure(figsize=(10, 5))
    plt.barh(by_weather.index, by_weather.values)
    plt.title("Average Traffic Volume by Weather Condition")
    plt.xlabel("Average traffic volume (vehicles/hour)")
    plt.ylabel("Weather")
    path = "part2_python/figures/2_traffic_by_weather.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved figure: %s", path)

    # Chart 3: Temperature vs traffic volume
    plt.figure(figsize=(10, 5))
    plt.scatter(df["temp"] - 273.15, df["traffic_volume"], s=2, alpha=0.2)
    plt.title("Temperature vs Traffic Volume")
    plt.xlabel("Temperature (°C)")
    plt.ylabel("Traffic volume (vehicles/hour)")
    path = "part2_python/figures/3_temperature_vs_traffic.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved figure: %s", path)


if __name__ == "__main__":
    main()