# Part 3 - Task 6.1: Model versioning
import logging
import mlflow

logger = logging.getLogger(__name__)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(module)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("capstone_part3/part3.log", mode="a")],
    )

    mlflow.set_tracking_uri("sqlite:///capstone_part3/mlflow.db")
    runs = mlflow.search_runs(experiment_names=["traffic_capstone"])

    metric_cols = [c for c in runs.columns if c.startswith("metrics.")]
    versions = runs[["tags.mlflow.runName", "start_time"] + metric_cols].copy()
    versions["start_time"] = versions["start_time"].astype(str)
    versions.columns = [c.replace("metrics.", "").replace("tags.mlflow.runName", "model_version")
                        for c in versions.columns]

    for _, row in versions.iterrows():
        logger.info("Model version: %s | trained %s", row["model_version"], row["start_time"][:19])
    versions.round(3).to_csv("capstone_part3/model_versions.csv", index=False)
    logger.info("Saved %d model versions to capstone_part3/model_versions.csv", len(versions))


if __name__ == "__main__":
    main()