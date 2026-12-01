# Part 3 - Task 6.5: Alerting
import logging
import pandas as pd

logger = logging.getLogger(__name__)

ERROR_DRIFT_LIMIT = 1.25   # ALERT if the monthly error is more than 25% worse than in training
TEMP_DRIFT_LIMIT = 5.0     # ALERT if a month is more than 5 C warmer/colder than the same month in training


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(module)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("capstone_part3/part3.log", mode="a")],
    )

    report = pd.read_csv("capstone_part3/monitoring_report.csv")

    statuses, reasons = [], []
    for _, row in report.iterrows():
        problems = []
        if row["error_vs_baseline"] > ERROR_DRIFT_LIMIT:
            problems.append(f"error drift ({row['error_vs_baseline']:.2f}x baseline)")
        if abs(row["temp_shift_c"]) > TEMP_DRIFT_LIMIT:
            problems.append(f"temperature drift ({row['temp_shift_c']:+.1f} C)")

        if problems:
            status = "ALERT / Requires investigation"
            logger.warning("%s | %s | %s", row["month"], status, ", ".join(problems))
        else:
            status = "PASS / Normal"
            logger.info("%s | %s", row["month"], status)
        statuses.append(status)
        reasons.append(", ".join(problems))

    report["status"] = statuses
    report["reason"] = reasons
    report.to_csv("capstone_part3/alert_dashboard.csv", index=False)
    logger.info("Saved alert dashboard to capstone_part3/alert_dashboard.csv")

    # Simple text dashboard for the person running the check
    print("\nMODEL MONITORING DASHBOARD")
    print(report[["month", "MAE", "error_vs_baseline", "temp_shift_c", "status"]].to_string(index=False))
    overall = "ALERT / Requires investigation" if "ALERT / Requires investigation" in statuses else "PASS / Normal"
    print(f"\nOverall system status: {overall}")


if __name__ == "__main__":
    main()