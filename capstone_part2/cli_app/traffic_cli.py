#Traffic Analytics Application
import logging
import sys
import pandas as pd

logger = logging.getLogger(__name__)


def traffic_on_date(df, date_text):
    try:
        date = pd.to_datetime(date_text, format="%Y-%m-%d").date()
    except ValueError:
        logger.error("Invalid date '%s' - please use the format YYYY-MM-DD", date_text)
        sys.exit(1)

    day = df[df["date_time"].dt.date == date]
    if day.empty:
        logger.error("No traffic data found for %s", date)
        sys.exit(1)

    print(f"Traffic on {date}:")
    print(f"  Hours recorded:       {len(day)}")
    print(f"  Total vehicles:       {day['traffic_volume'].sum():,}")
    print(f"  Average per hour:     {day['traffic_volume'].mean():,.0f}")
    print(f"  Busiest hour:         {day.loc[day['traffic_volume'].idxmax(), 'hour']}:00")


def peak_hours(df):
    by_hour = df.groupby("hour")["traffic_volume"].mean().sort_values(ascending=False)
    print("Top 5 busiest hours (average vehicles per hour):")
    for hour, volume in by_hour.head(5).items():
        print(f"  {hour:02d}:00  ->  {volume:,.0f}")


def compare_weekday_weekend(df):
    weekday = df[df["is_weekend"] == 0]["traffic_volume"].mean()
    weekend = df[df["is_weekend"] == 1]["traffic_volume"].mean()
    print("Average traffic per hour:")
    print(f"  Weekday:  {weekday:,.0f}")
    print(f"  Weekend:  {weekend:,.0f}")
    print(f"  Weekdays are {(weekday - weekend) / weekend:.0%} busier than weekends")


def main():
    # Logging setup: show on screen AND add to pipeline.log
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(module)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("capstone_part2/pipeline.log", mode="a")],
    )

    if len(sys.argv) < 2:
        logger.error("No command given. Use one of: date YYYY-MM-DD, peak, compare")
        sys.exit(1)

    command = sys.argv[1]
    arguments = sys.argv[2:]
    logger.info("Command: %s | Arguments: %s", command, arguments)

    try:
        df = pd.read_csv("capstone_part2/traffic_features.csv", parse_dates=["date_time"])
    except FileNotFoundError:
        logger.error("traffic_features.csv not found - run feature_engineering.py first", exc_info=True)
        sys.exit(1)

    if command == "date":
        if not arguments:
            logger.error("The 'date' command needs a date, e.g. date 2016-09-05")
            sys.exit(1)
        traffic_on_date(df, arguments[0])
    elif command == "peak":
        peak_hours(df)
    elif command == "compare":
        compare_weekday_weekend(df)
    else:
        logger.error("Unknown command '%s'. Use one of: date YYYY-MM-DD, peak, compare", command)
        sys.exit(1)


if __name__ == "__main__":
    main()