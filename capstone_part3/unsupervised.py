# Part 3 - Task 2: Unsupervised Machine Learning
import logging
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# Weather severity score: 0 = calm, 1 = moderate, 2 = severe / low visibility
WEATHER_SEVERITY = {"Clear": 0, "Clouds": 0, "Drizzle": 1, "Rain": 1, "Haze": 1,
                    "Mist": 2, "Fog": 2, "Smoke": 2, "Snow": 2, "Thunderstorm": 2, "Squall": 2}


def time_of_day(hour):
    if hour < 6:
        return "Night"
    elif hour < 10:
        return "Morning_rush"
    elif hour < 15:
        return "Midday"
    elif hour < 19:
        return "Evening_rush"
    return "Evening"


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(module)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("capstone_part3/part3.log", mode="a")],
    )

    df = pd.read_csv("capstone_part3/ml_dataset.csv")
    logger.info("Loaded data: %d rows", len(df))

    # ---------- 1. K-means clustering ----------
    df["weather_severity"] = df["weather_main"].map(WEATHER_SEVERITY)
    cluster_cols = ["hour", "weather_severity", "traffic_volume"]
    scaled = StandardScaler().fit_transform(df[cluster_cols])

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(scaled)

    summary = df.groupby("cluster")[cluster_cols].mean().round(1)
    summary["rows"] = df["cluster"].value_counts().sort_index()
    summary.to_csv("capstone_part3/kmeans_clusters.csv")
    for cluster, row in summary.iterrows():
        logger.info("Cluster %d | avg hour %.1f | avg weather severity %.1f | avg traffic %.0f | %d rows",
                    cluster, row["hour"], row["weather_severity"], row["traffic_volume"], row["rows"])
    logger.info("Saved cluster summary to capstone_part3/kmeans_clusters.csv")

    # ---------- 2. Association rule mining ----------
    # Turn each row into a "basket" of items, e.g. time=Morning_rush, day=Weekday, weather=Clear, congestion=Severe
    items = pd.DataFrame({
        "time": df["hour"].apply(time_of_day),
        "day": df["is_weekend"].map({0: "Weekday", 1: "Weekend"}),
        "weather": df["weather_main"],
        "congestion": df["congestion_category"],
    })
    baskets = pd.get_dummies(items, prefix_sep="=").astype(bool)

    frequent = apriori(baskets, min_support=0.02, use_colnames=True)
    rules = association_rules(frequent, metric="lift", min_threshold=1.0)

    # Keep rules that predict a congestion level
    rules = rules[rules["consequents"].apply(lambda c: len(c) == 1 and list(c)[0].startswith("congestion="))]
    rules = rules[~rules["antecedents"].apply(lambda a: any(i.startswith("congestion=") for i in a))]
    rules["congestion"] = rules["consequents"].apply(lambda c: list(c)[0])

    # Top 3 rules (highest lift) for each congestion level
    top = (rules.sort_values("lift", ascending=False)
                .groupby("congestion").head(3)
                .sort_values(["congestion", "lift"], ascending=[True, False]))

    top_out = top[["antecedents", "congestion", "support", "confidence", "lift"]].copy()
    top_out["antecedents"] = top_out["antecedents"].apply(lambda s: " AND ".join(sorted(s)))
    top_out.round(3).to_csv("capstone_part3/association_rules.csv", index=False)

    for _, r in top_out.iterrows():
        logger.info("Rule: IF %s THEN %s | confidence %.2f | lift %.2f",
                    r["antecedents"], r["congestion"], r["confidence"], r["lift"])
    logger.info("Saved top rules to capstone_part3/association_rules.csv")


if __name__ == "__main__":
    main()