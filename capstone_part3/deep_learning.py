# Part 3 - Task 3: Deep Learning with Explainability
import logging
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor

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

    split = int(len(df) * 0.8)
    train, test = df.iloc[:split], df.iloc[split:]
    logger.info("Loaded data: %d train rows, %d test rows", len(train), len(test))

    # ---------- 1. Neural network for demand prediction ----------
    nn = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=42)
    nn.fit(train[FEATURES], train["traffic_volume"])
    pred = nn.predict(test[FEATURES])
    logger.info("Neural network (64-32 hidden units) | MAE = %.1f | R2 = %.3f",
                mean_absolute_error(test["traffic_volume"], pred), r2_score(test["traffic_volume"], pred))
    joblib.dump(nn, "capstone_part3/models/regression_NeuralNetwork.joblib")
    logger.info("Saved neural network to capstone_part3/models/regression_NeuralNetwork.joblib")

    # ---------- 2. SHAP explainability ----------
    # Neural networks are hard to explain directly, so SHAP is applied to the Gradient Boosting
    # model from Task 1, which is trained on the same features to predict the same target.
    tree_model = joblib.load("capstone_part3/models/regression_GradientBoostingRegressor.joblib")
    sample = test[FEATURES].sample(1000, random_state=42)
    shap_values = shap.TreeExplainer(tree_model).shap_values(sample)

    importance = pd.Series(np.abs(shap_values).mean(axis=0), index=FEATURES).sort_values(ascending=False)
    for feature, value in importance.head(5).items():
        logger.info("SHAP importance | %s | mean impact %.0f vehicles/hour", feature, value)

    os.makedirs("capstone_part3/figures", exist_ok=True)
    shap.summary_plot(shap_values, sample, show=False)
    plt.title("SHAP: which features drive the traffic volume prediction")
    plt.savefig("capstone_part3/figures/shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved figure: capstone_part3/figures/shap_summary.png")


if __name__ == "__main__":
    main()