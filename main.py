"""
Runs the whole project in order, from downloading the data to comparing the bus plans.

How to run:
- python main.py
  Runs every step and skips the ones already finished.
- python main.py --rerun-notebooks
  Runs all the notebooks again.
- python main.py --rerun-ga
  Runs the GA and NSGA-II again.

Steps:
1. Download monthly ridership and trip types (data_download.py)
2. Select bus routes (01_route_selection.ipynb)
3. Download hourly ridership and travel times (data_download.py)
4. Analyse data and define time blocks (02_eda.ipynb)
5. Clean data and set gene ranges (clean_data.py)
6. Build forecast features (features.py)
7. Forecast ridership (03_demand_forecast.ipynb)
8. Generate demand and travel time scenarios (scenarios.py)
9. Optimise bus allocation (evaluation.py)
10. Evaluate bus plans (04_optimisation.ipynb)

Each month of data is saved once downloaded, so later runs only fetch missing months.
"""
import argparse
import logging
import os
import sys
import time
from itertools import count
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from src import clean_data, data_download, evaluation, features, scenarios

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ROOT / "notebooks"
PROCESSED = ROOT / "data" / "processed"

log = logging.getLogger("pipeline")

# Counter for the step numbers
step_numbers = count(1)


def log_step(title: str) -> None:
    """Log the start of a step."""
    print(file=sys.stderr)
    log.info("Step %d: %s", next(step_numbers), title)


def run_notebook(name: str) -> None:
    """Execute a notebook top to bottom and save it with its new outputs."""
    path = NOTEBOOKS / name
    log.info("Running %s ...", name)
    start = time.time()
    nb = nbformat.read(path, as_version=4)
    # Show charts inside the notebook
    os.environ.pop("MPLBACKEND", None)
    NotebookClient(nb, timeout=1800, kernel_name="python3",
                   resources={"metadata": {"path": str(NOTEBOOKS)}}).execute()
    nbformat.write(nb, path)
    log.info("%s finished in %.0f s", name, time.time() - start)


def process_notebook(name: str, output: Path, rerun: bool) -> None:
    """Run a notebook, or skip it if its output already exists."""
    if output.exists() and not rerun:
        log.info("Skipping %s (%s already exists)", name, output.name)
    else:
        run_notebook(name)


def main(rerun_notebooks: bool, rerun_ga: bool) -> None:
    start = time.time()
    log_step("Downloading monthly ridership and trip types")
    if (data_download.RAW_DIR / "monthly_ridership.csv").exists():
        log.info("Skipping (monthly_ridership.csv already exists)")
    else:
        data_download.download_monthly_ridership()
    if (data_download.RAW_DIR / "route_types.csv").exists():
        log.info("Skipping (route_types.csv already exists)")
    else:
        data_download.download_route_types()

    log_step("Selecting bus routes")
    process_notebook("01_route_selection.ipynb", PROCESSED / "selected_routes.csv", rerun_notebooks)

    log_step("Downloading hourly ridership and travel times")
    data_download.download_hourly_ridership()
    data_download.download_travel_times()

    log_step("Analysing data and defining time blocks")
    process_notebook("02_eda.ipynb", PROCESSED / "time_blocks.csv", rerun_notebooks)

    log_step("Cleaning data and setting gene ranges")
    clean_data.main()

    log_step("Building forecast features")
    features.main()

    log_step("Forecasting ridership")
    process_notebook("03_demand_forecast.ipynb", ROOT / "results" / "ml" / "test_predictions.csv", rerun_notebooks)

    log_step("Generating demand and travel time scenarios")
    scenarios.main()

    log_step("Optimising bus allocation")
    if (evaluation.RESULTS_DIR / "plans.csv").exists() and not rerun_ga:
        log.info("Skipping (plans.csv already exists, use --rerun-ga to run it again)")
    else:
        evaluation.main()

    log_step("Evaluating bus plans")
    process_notebook("04_optimisation.ipynb", ROOT / "results" / "ga" / "summary.csv", rerun_notebooks or rerun_ga)

    print()
    log.info("Pipeline finished in %.0f min. Outputs saved to the results folder.", (time.time() - start) / 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the data pipeline from the downloads to the evaluated bus plans.")
    parser.add_argument("--rerun-notebooks", action="store_true",
                        help="re-run the notebooks even if their outputs exist")
    parser.add_argument("--rerun-ga", action="store_true",
                        help="run the GA and NSGA-II again even if their results exist")
    args = parser.parse_args()
    main(args.rerun_notebooks, args.rerun_ga)
