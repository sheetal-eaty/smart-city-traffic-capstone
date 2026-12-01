# Part 3: Machine Learning and AI for Smart City Traffic

## Accident data statement
**No real accident dataset was sourced.** This project uses a **documented proxy accident-risk label**:
an hour is labelled `high_risk = 1` when congestion is High or Severe **and** the weather is severe
(Thunderstorm, Snow, Squall) or low visibility (Mist, Fog, Haze, Smoke).
This proxy only demonstrates the classification workflow and must **not** be read as a prediction of real accidents.

## Project structure
| File | Task |
|---|---|
| `prepare_data.py` | Congestion category and proxy accident-risk label |
| `supervised_models.py` | Task 1 supervised models, Task 4 / 6.2 MLflow tracking |
| `unsupervised.py` | Task 2 K-means clustering and association rules |
| `deep_learning.py` | Task 3 neural network and SHAP explainability |
| `recommendation.py` | Task 5 travel time recommendation system |
| `model_versions.py` | Task 6.1 model versioning |
| `api.py` | Task 6.3 deployment mock-up (FastAPI) |
| `monitoring.py` | Task 6.4 monitoring |
| `alerting.py` | Task 6.5 alerting dashboard |
| `models/` | Saved models |
| `mlflow.db`, `mlruns/` | MLflow logs |
| `figures/shap_summary.png` | SHAP chart |
| `part3.log` | Log file for all Part 3 scripts |
| `part3_final_and_bias_report.pdf` | Final report and bias and fairness report |

## How to run
Run from the top folder of the repository, after running the Part 2 scripts.

```bash
pip install pandas numpy matplotlib scikit-learn mlxtend shap mlflow fastapi uvicorn joblib
python capstone_part3/prepare_data.py
python capstone_part3/supervised_models.py
python capstone_part3/unsupervised.py
python capstone_part3/deep_learning.py
python capstone_part3/recommendation.py weekday
python capstone_part3/model_versions.py
python capstone_part3/monitoring.py
python capstone_part3/alerting.py
```

To start the API:
```bash
uvicorn capstone_part3.api:app --port 8000
```
Then send a POST request to `/predict`, or open `http://localhost:8000/docs`.

## Logging
Every script uses `logging.getLogger(__name__)` and writes to both the console and `capstone_part3/part3.log`.
INFO is used for normal milestones, WARNING for monitoring alerts and data issues, and ERROR for problems that stop a script.