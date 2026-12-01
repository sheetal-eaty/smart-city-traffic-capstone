# Smart City Traffic Intelligence: From Data Analytics to AI-Powered Mobility

NUS SoC AMLDS Capstone Project using the Metro Interstate Traffic Volume dataset (I-94, 2012–2018).

## Repository structure
```
data/                     Raw dataset
part1_data_analytics/     Part 1: SQL queries and statistical analysis
capstone_part2/           Part 2: Python data pipeline, features, charts, CLI app
capstone_part3/           Part 3: Machine learning, MLOps and responsible AI
```

## Part 1: Data Analytics
- `sql/part1_queries.sql`: SQLite queries for Tasks 1 to 3
- `statistics/part1_statistical_analysis.pdf`: statistical and probability analysis

## Part 2: Python Pipeline
See `capstone_part2/README.md` for how to run it and how logging is set up.

## Part 3: Machine Learning and AI
See `capstone_part3/README.md`. A **documented proxy accident-risk label** was used, as no real accident dataset was provided.

## Setup
```bash
pip install pandas numpy matplotlib scikit-learn mlxtend shap mlflow fastapi uvicorn joblib
```
Run all scripts from the top folder of this repository.