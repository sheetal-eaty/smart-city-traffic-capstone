# Part 3 - Task 1: Supervised Machine Learning (with MLflow experiment tracking for Tasks 4 and 6)
# Regression: predict traffic_volume | Classification: predict high_risk (proxy accident label)
# Two algorithms each: a simple baseline and a tree-based ensemble.

import logging
import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, precision_score,
                             r2_score, recall_score, roc_auc_score)

logger = logging.getLogger(__name__)

# Common feature set: time features, cyclical encodings, holiday flag, weather encodings
FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "is_holiday",
            "temp_scaled", "clouds_all_scaled", "is_raining",
            "weather_Clear", "weather_Clouds", "weather_Drizzle", "weather_Fog", "weather_Haze",
            "weather_Mist", "weather_Rain", "weather_Smoke", "weather_Snow", "weather_Squall",
            "weather_Thunderstorm"]


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(module)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("capstone_part3/part3.log", mode="a")],
    )

    df = pd.read_csv("capstone_part3/ml_dataset.csv", parse_dates=["date_time"], keep_default_na=False)
    df = df.sort_values("date_time")

    # Holiday flag (the holiday name is only on the midnight row, so flag the whole day)
    holiday_dates = df.loc[df["holiday"] != "None", "date_time"].dt.date
    df["is_holiday"] = df["date_time"].dt.date.isin(holiday_dates).astype(int)
    # Cyclical encoding of day of week (Sunday is next to Monday)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    logger.info("Loaded data: %d rows, using %d features", len(df), len(FEATURES))

    # Time-based split: train on the first 80%, test on the last 20%
    split = int(len(df) * 0.8)
    train, test = df.iloc[:split], df.iloc[split:]
    logger.info("Train: %d rows | Test: %d rows", len(train), len(test))

    # MLflow: runs saved in capstone_part3/mlflow.db, models in capstone_part3/mlruns/
    mlflow.set_tracking_uri("sqlite:///capstone_part3/mlflow.db")
    if mlflow.get_experiment_by_name("traffic_capstone") is None:
        mlflow.create_experiment("traffic_capstone", artifact_location="capstone_part3/mlruns")
    mlflow.set_experiment("traffic_capstone")

    # ---------- Regression: predict traffic_volume ----------
    regressors = {
        "LinearRegression": LinearRegression(),
        "GradientBoostingRegressor": GradientBoostingRegressor(n_estimators=200, max_depth=4, random_state=42),
    }
    for name, model in regressors.items():
        with mlflow.start_run(run_name=f"regression_{name}"):
            model.fit(train[FEATURES], train["traffic_volume"])
            pred = model.predict(test[FEATURES])
            mae = mean_absolute_error(test["traffic_volume"], pred)
            r2 = r2_score(test["traffic_volume"], pred)
            mlflow.log_params({"task": "regression", "model": name})
            mlflow.log_metrics({"MAE": mae, "R2": r2})
            mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
        joblib.dump(model, f"capstone_part3/models/regression_{name}.joblib")
        logger.info("Regression | %s | MAE = %.1f | R2 = %.3f", name, mae, r2)

    # ---------- Classification: predict high_risk ----------
    classifiers = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "GradientBoostingClassifier": GradientBoostingClassifier(n_estimators=200, max_depth=4, random_state=42),
    }
    for name, model in classifiers.items():
        with mlflow.start_run(run_name=f"classification_{name}"):
            model.fit(train[FEATURES], train["high_risk"])
            pred = model.predict(test[FEATURES])
            prob = model.predict_proba(test[FEATURES])[:, 1]
            metrics = {
                "accuracy": accuracy_score(test["high_risk"], pred),
                "precision": precision_score(test["high_risk"], pred, zero_division=0),
                "recall": recall_score(test["high_risk"], pred),
                "f1": f1_score(test["high_risk"], pred),
                "roc_auc": roc_auc_score(test["high_risk"], prob),
            }
            mlflow.log_params({"task": "classification", "model": name})
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
        joblib.dump(model, f"capstone_part3/models/classification_{name}.joblib")
        logger.info("Classification | %s | Accuracy = %.3f | Precision = %.3f | Recall = %.3f | F1 = %.3f | ROC AUC = %.3f",
                    name, *metrics.values())

    logger.info("Saved 4 models to capstone_part3/models/ and logged 4 runs to MLflow")


if __name__ == "__main__":
    main()
    