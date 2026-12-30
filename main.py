"""Run the whole project pipeline in order from the downloads to the evaluated bus plans.

    python main.py                     run every step, skipping finished ones
    python main.py --rerun-notebooks   also re-run the notebooks (refreshes their outputs)
    python main.py --rerun-ga          also run the GA and NSGA-II again

Steps:
    1. Download monthly totals and trip types      src/data_download.py
    2. Pick the 15 routes                           notebooks/01_route_selection.ipynb
    3. Download hourly ridership and segment speeds src/data_download.py
    4. EDA and time blocks                          notebooks/02_eda.ipynb
    5. Clean tables (demand, travel times, slots)   src/clean_data.py
    6. Feature table for the forecast               src/features.py
    7. Demand forecast (ML)                         notebooks/03_demand_forecast.ipynb
    8. Scenarios for the planning weeks             src/scenarios.py
    9. GA and NSGA-II runs                          src/evaluation.py
   10. Results and charts                           notebooks/04_optimisation.ipynb

Downloads are cached month by month, so re-runs only fetch what is missing.
"""
import argparse
import logging
import os
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from src import clean_data, data_download, evaluation, features, scenarios

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ROOT / "notebooks"
PROCESSED = ROOT / "data" / "processed"

log = logging.getLogger("pipeline")


def run_notebook(name: str) -> None:
    """Execute a notebook top to bottom and save it with its new outputs."""
    path = NOTEBOOKS / name
    log.info("Running %s ...", name)
    start = time.time()
    nb = nbformat.read(path, as_version=4)
    os.environ.pop("MPLBACKEND", None)        # PyCharm sets this, which stops charts showing in the notebook
    NotebookClient(nb, timeout=1800, kernel_name="python3",
                   resources={"metadata": {"path": str(NOTEBOOKS)}}).execute()
    nbformat.write(nb, path)
    log.info("%s finished in %.0f s", name, time.time() - start)


def notebook_step(name: str, output: Path, rerun: bool) -> None:
    """Run a notebook unless its output file already exists."""
    if output.exists() and not rerun:
        log.info("Skipping %s (%s already exists)", name, output.name)
    else:
        run_notebook(name)


def main(rerun_notebooks: bool, rerun_ga: bool) -> None:
    log.info("Step 1: downloading monthly ridership totals and trip types for all routes")
    if (data_download.RAW_DIR / "monthly_totals_by_route.csv").exists():
        log.info("Skipping (monthly_totals_by_route.csv already exists)")
    else:
        data_download.download_monthly_totals()
    if (data_download.RAW_DIR / "route_types.csv").exists():
        log.info("Skipping (route_types.csv already exists)")
    else:
        data_download.download_route_types()

    log.info("Step 2: running route selection (notebooks/01_route_selection.ipynb)")
    notebook_step("01_route_selection.ipynb", PROCESSED / "selected_routes.csv", rerun_notebooks)

    log.info("Step 3: downloading hourly ridership and segment speeds for the selected routes")
    data_download.download_hourly_ridership()
    data_download.download_segment_speeds()

    log.info("Step 4: running EDA and time blocks (notebooks/02_eda.ipynb)")
    notebook_step("02_eda.ipynb", PROCESSED / "time_blocks.csv", rerun_notebooks)

    log.info("Step 5: cleaning data into demand, travel time and slot tables")
    clean_data.main()

    log.info("Step 6: building the feature table for the forecast")
    features.main()

    log.info("Step 7: running the demand forecast (notebooks/03_demand_forecast.ipynb)")
    notebook_step("03_demand_forecast.ipynb", ROOT / "results" / "ml" / "test_predictions.csv", rerun_notebooks)
    log.info("Step 8: building the ridership and travel time scenarios")
    scenarios.main()

    log.info("Step 9: running the GA and NSGA-II on every planning week (takes several minutes)")
    if (evaluation.RESULTS_DIR / "plans.csv").exists() and not rerun_ga:
        log.info("Skipping (plans.csv already exists, use --rerun-ga to run it again)")
    else:
        evaluation.main()

    log.info("Step 10: comparing the bus plans (notebooks/04_optimisation.ipynb)")
    notebook_step("04_optimisation.ipynb", ROOT / "results" / "ga" / "summary.csv", rerun_notebooks or rerun_ga)
    log.info("Pipeline finished")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the data pipeline from the downloads to the evaluated bus plans.")
    parser.add_argument("--rerun-notebooks", action="store_true",
                        help="re-run the notebooks even if their outputs exist")
    parser.add_argument("--rerun-ga", action="store_true",
                        help="run the GA and NSGA-II again even if their results exist")
    args = parser.parse_args()
    main(args.rerun_notebooks, args.rerun_ga)
