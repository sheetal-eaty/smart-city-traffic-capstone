# Part 2: Python Data Pipeline and Traffic Analysis

This part cleans the Metro Interstate Traffic Volume dataset, creates features for machine learning,
makes charts, and provides a small command-line app for querying traffic.

## Project structure

```
capstone_part2/
├── pipeline.py               # Task 1: load, check and clean the raw data
├── feature_engineering.py    # Task 2: create ML-ready features
├── visualizations.py         # Task 3: make and save 3 charts
├── cli_app/
│   └── traffic_cli.py        # Task 4: command-line traffic query app
├── figures/                  # charts saved by visualizations.py
├── cleaned_traffic.csv       # output of pipeline.py
├── traffic_features.csv      # output of feature_engineering.py
├── pipeline.log              # log file written by all scripts
└── README.md
```

The raw data is in `data/Metro_Interstate_Traffic_Volume.csv` at the top of the repository.

## How to run

Install the libraries once:

```bash
pip install pandas numpy matplotlib
```

Run the scripts **from the top folder of the repository**, in this order
(each one uses the output of the one before):

```bash
python capstone_part2/pipeline.py
python capstone_part2/feature_engineering.py
python capstone_part2/visualizations.py
```

Add `--debug` to any of them to also see DEBUG messages, for example:

```bash
python capstone_part2/pipeline.py --debug
```

## Command-line app

```bash
python capstone_part2/cli_app/traffic_cli.py date 2016-09-05   # traffic on one date
python capstone_part2/cli_app/traffic_cli.py peak              # top 5 busiest hours
python capstone_part2/cli_app/traffic_cli.py compare           # weekday vs weekend traffic
```

Wrong input (for example `date 05/09/2016` or an unknown command) gives a clear ERROR message
instead of crashing.

## Logging configuration

- Every file creates its own logger with `logging.getLogger(__name__)`.
- The handlers are set up only inside each script's `main()` function, which runs only when
  that script is started directly (`if __name__ == "__main__":`).
- Logs are written to **both the console and `capstone_part2/pipeline.log`**.
  `pipeline.py` starts a fresh log file; the other scripts add to the end of it.
- Each log line shows: **timestamp | level | module name | message**, for example:

```
2026-11-30 14:19:25,145 | INFO | pipeline | Loaded data: 48204 rows, 9 columns
```

### What each log level means

| Level | Used for | Example |
|---|---|---|
| DEBUG | Detailed internal values for troubleshooting (only shown with `--debug`) | Monthly medians, scaling min/max, congestion thresholds |
| INFO | Normal progress | Data loaded, step completed, file saved |
| WARNING | Data was changed but the pipeline can continue | Duplicate rows dropped, impossible values replaced |
| ERROR | Something stopped the program | File not found, invalid date in the CLI app |

`print()` is only used in the CLI app to show the answer to the user's command.