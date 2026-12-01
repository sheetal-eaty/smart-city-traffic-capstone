# Part 3 - Task 5: Traffic Recommendation System

import logging
import sys
import pandas as pd

logger = logging.getLogger(__name__)

TRAVEL_HOURS = range(6, 22)     # hours people normally travel (6am to 10pm)
WORKING_HOURS = range(9, 18)    # daytime hours (9am to 6pm), for people who must travel during the day


def quietest_window(by_hour, hours):
    """Return (start hour, end hour, average traffic) of the quietest 2-hour window within the given hours."""
    two_hour = by_hour[by_hour.index.isin(hours)].rolling(2).mean().dropna()
    end = two_hour.idxmin()
    return end - 1, end + 1, two_hour.min()


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(module)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("capstone_part3/part3.log", mode="a")],
    )

    if len(sys.argv) < 2 or sys.argv[1].lower() not in ["weekday", "weekend"]:
        logger.error("Please give a day type: weekday or weekend (optionally followed by a weather, e.g. Rain)")
        sys.exit(1)
    day_type = sys.argv[1].lower()
    weather = sys.argv[2].title() if len(sys.argv) > 2 else None
    logger.info("Recommendation request | day type: %s | weather: %s", day_type, weather)

    df = pd.read_csv("capstone_part3/ml_dataset.csv")
    data = df[df["is_weekend"] == (1 if day_type == "weekend" else 0)]

    # Use the weather condition only if there is enough history for it
    if weather:
        weather_data = data[data["weather_main"] == weather]
        if len(weather_data) < 200:
            logger.warning("Only %d records for weather '%s' - using all weather conditions instead",
                           len(weather_data), weather)
            weather = None
        else:
            data = weather_data

    # Average traffic for each hour of the day
    by_hour = data[data["hour"].isin(TRAVEL_HOURS)].groupby("hour")["traffic_volume"].mean()

    day_start, day_end, day_avg = quietest_window(by_hour, WORKING_HOURS)
    any_start, any_end, any_avg = quietest_window(by_hour, TRAVEL_HOURS)
    busiest = by_hour.idxmax()
    logger.info("Daytime window %02d:00-%02d:00 (avg %.0f) | quietest window %02d:00-%02d:00 (avg %.0f) | busiest hour %02d:00 (avg %.0f)",
                day_start, day_end, day_avg, any_start, any_end, any_avg, busiest, by_hour.max())

    conditions = f"a {day_type} journey" + (f" in {weather.lower()} conditions" if weather else "")
    print(f"For {conditions}, consider travelling between {day_start:02d}:00 and {day_end:02d}:00, "
          f"when historical traffic volumes are typically lower (about {day_avg:,.0f} vehicles/hour).")
    print(f"If your timing is flexible, the quietest window is {any_start:02d}:00-{any_end:02d}:00 "
          f"(about {any_avg:,.0f} vehicles/hour).")
    print(f"Try to avoid {busiest:02d}:00-{busiest + 1:02d}:00, the busiest hour "
          f"(about {by_hour.max():,.0f} vehicles/hour).")


if __name__ == "__main__":
    main()