# Part 3 - Data preparation: congestion category and proxy accident-risk label
import logging
import pandas as pd

logger = logging.getLogger(__name__)

SEVERE_WEATHER = ["Thunderstorm", "Snow", "Squall"]


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(module)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("capstone_part3/part3.log", mode="w")],
    )

    df = pd.read_csv("capstone_part2/traffic_features.csv")
    logger.info("Loaded data: %d rows, %d columns", df.shape[0], df.shape[1])

    # Congestion category (data-driven quartiles of traffic_volume)
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.5, 0.75]).values

    def bucket(v):
        if v <= q1:
            return "Low"
        elif v <= q2:
            return "Medium"
        elif v <= q3:
            return "High"
        return "Severe"

    df["congestion_category"] = df["traffic_volume"].apply(bucket)

    # Proxy accident-risk label
    # High risk = severe/low-visibility weather conditions occurring
    # together with High/Severe congestion.
    high_congestion = df["congestion_category"].isin(["High", "Severe"])
    risky_weather = (
        df["weather_main"].isin(SEVERE_WEATHER)
        | (df["is_low_visibility"] == 1)
    )
    df["high_risk"] = (high_congestion & risky_weather).astype(int)
    logger.info("Created high_risk label: %d high-risk rows", df["high_risk"].sum())

    df.to_csv("capstone_part3/ml_dataset.csv", index=False)
    logger.info("Saved capstone_part3/ml_dataset.csv: %d rows, %d columns", df.shape[0], df.shape[1])


if __name__ == "__main__":
    main()