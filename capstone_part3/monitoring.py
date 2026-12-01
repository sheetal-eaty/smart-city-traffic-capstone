# Part 3 - Task 6.4: Monitoring
import logging
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from supervised_models import FEATURES

logger = logging.getLogger(__name__)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(module)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("capstone_part3/part3.log", mode="a")],
    )

    df = pd.read_csv("capstone_part3/ml_dataset.csv", parse_dates=["date_time"], keep_default_na=False)
    df = df.sort_values("date_time")
    holiday_dates = df.loc[df["holiday"] != "None", "date_time"].dt.date
    df["is_holiday"] = df["date_time"].dt.date.isin(holiday_dates).astype(int)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    model = joblib.load("capstone_part3/models/regression_GradientBoostingRegressor.joblib")
    split = int(len(df) * 0.8)
    reference, live = df.iloc[:split], df.iloc[split:]

    baseline_mae = mean_absolute_error(reference["traffic_volume"], model.predict(reference[FEATURES]))
    logger.info("Baseline error on training period: MAE = %.1f", baseline_mae)

    results = []
    for month, batch in live.groupby(live["date_time"].dt.to_period("M")):
        # Prediction error drift
        mae = mean_absolute_error(batch["traffic_volume"], model.predict(batch[FEATURES]))
        # Feature drift: compare with the same calendar month in training (avoids false alarms from normal seasons)
        same_month = reference[reference["date_time"].dt.month == month.month]
        temp_shift = batch["temp"].mean() - same_month["temp"].mean()

        logger.info("%s | MAE %.1f (%.2fx baseline) | temperature shift %+.1f C",
                    month, mae, mae / baseline_mae, temp_shift)
        results.append({"month": str(month), "rows": len(batch), "MAE": round(mae, 1),
                        "error_vs_baseline": round(mae / baseline_mae, 2), "temp_shift_c": round(temp_shift, 1)})

    pd.DataFrame(results).to_csv("capstone_part3/monitoring_report.csv", index=False)
    logger.info("Saved monitoring results to capstone_part3/monitoring_report.csv")


if __name__ == "__main__":
    main()