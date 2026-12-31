# Bus fleet allocation with machine learning and a genetic algorithm

Plans how many buses to run on 15 Brooklyn bus routes in 6 weekday time blocks. A LightGBM model forecasts the riders, the forecast is turned into 30 possible futures, and a genetic algorithm (GA) finds the plan with the lowest passenger cost, using no more bus-hours than the MTA.

## Install

The project uses Python 3.12. Open a terminal in the project folder:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Mac or Linux, use `source .venv/bin/activate` for the second line and delete the `pywinpty` line from `requirements.txt`, because it is only for Windows.

## Run

| Command | What it does |
|---|---|
| `python main.py` | Runs every step and skips the main ones that are already finished |
| `python main.py --rerun-notebooks --rerun-ga` | Runs the whole experiment again (about 14 minutes on 15 processor cores) |

If the `data/raw` folder is empty, `main.py` downloads the data first. This needs an internet connection and takes longer.

## Demo

Open `notebooks/05_demo.ipynb` and run all the cells. It loads the saved model, forecasts one week, builds the 30 futures and runs the GA live. It takes about a minute and saves nothing.

Change `WEEK`, `WHAT_IF_ROUTE` or `DEMAND_INCREASE` at the top to try another case. The demo needs `data/processed`, `models` and `results`, so run `main.py` first if they are missing.

## Folders

| Folder or file | What is inside |
|---|---|
| `main.py` | Runs the whole project in order |
| `src/` | Download, cleaning, features, scenarios, fitness, GA and evaluation |
| `notebooks/` | 01 route selection, 02 data analysis, 03 forecast, 04 results, 05 demo |
| `data/` | Raw and processed data |
| `models/` | The trained LightGBM model |
| `results/` | Forecast scores, GA results and figures |

## Data

Public MTA bus data from [data.ny.gov](https://data.ny.gov), January 2025 to November 2026: ridership and bus travel times.
