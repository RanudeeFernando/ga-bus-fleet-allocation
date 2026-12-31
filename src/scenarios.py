"""
Builds 30 possible futures (scenarios) for each planning week.

Inputs:
- test_predictions.csv: ridership forecasts for the test months
- validation_residuals.csv: forecast errors in the validation months
- features.csv: holiday impact of each day
- travel_times_by_block.csv: round-trip time per route, month and block

Outputs:
- expected_demand.csv: average weekday forecast per planning week, route and block
- scenarios.csv: ridership and round-trip time in every scenario

Each scenario uses the forecast errors of one real day and the travel times of one real month.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
ML_DIR = ROOT / "results" / "ml"

# Number of possible futures, and the seed that gives the same ones in every run
N_SCENARIOS = 30
SEED = 42

# Last month of the training data
TRAIN_END_MONTH = "2026-04"

# Columns that identify one gene
SLOT = ["route", "block"]

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def pick_planning_weeks(forecast: pd.DataFrame, n_slots: int) -> list[pd.Timestamp]:
    """Return the Monday of the first complete week without holidays in each test month."""
    # Keep weekdays that are not holidays and have data for every route and block
    ordinary = forecast[(forecast["holiday_impact"] == 0) & (forecast["service_date"].dt.dayofweek < 5)]
    slots_per_day = ordinary.groupby("service_date").size()
    good_days = set(slots_per_day[slots_per_day == n_slots].index)

    weeks = {}
    for monday in sorted(d for d in good_days if d.dayofweek == 0):
        week = pd.date_range(monday, periods=5)
        if set(week) <= good_days and week[-1].month == monday.month:
            # Keep only the first good week of the month
            weeks.setdefault(monday.month, monday)
    return list(weeks.values())


def expected_demand(forecast: pd.DataFrame, weeks: list[pd.Timestamp]) -> pd.DataFrame:
    """Return the average weekday forecast for each planning week, route and block."""
    monday = forecast["service_date"] - pd.to_timedelta(forecast["service_date"].dt.dayofweek, unit="D")
    in_week = monday.isin(weeks) & (forecast["service_date"].dt.dayofweek < 5)
    return (forecast[in_week].assign(week_start=monday[in_week])
            .groupby(["week_start"] + SLOT, as_index=False)["predicted"].mean()
            .rename(columns={"predicted": "expected_demand"}))


def error_table(residuals: pd.DataFrame) -> pd.DataFrame:
    """Return the forecast errors as a share of the forecast, with one row per validation weekday."""
    ordinary = residuals[(residuals["holiday_impact"] == 0) & (residuals["day_of_week"] < 5)]
    error = ordinary.assign(error=ordinary["residual"] / ordinary["predicted"])
    return error.pivot(index="service_date", columns=SLOT, values="error").dropna()


def travel_time_table(travel: pd.DataFrame) -> pd.DataFrame:
    """Return the round-trip times in minutes, with one row per training month."""
    train = travel[travel["month"] <= TRAIN_END_MONTH]
    return train.pivot(index="month", columns=SLOT, values="T_min").dropna()


def build_scenarios(expected: pd.DataFrame, errors: pd.DataFrame, travel: pd.DataFrame) -> pd.DataFrame:
    """Return the ridership and round-trip time of every slot in each scenario."""
    # Pick 30 random days of errors and 30 random months of travel times
    rng = np.random.default_rng(SEED)
    error_days = rng.choice(errors.index, N_SCENARIOS)
    travel_months = rng.choice(travel.index, N_SCENARIOS)

    scenarios = []
    for number, (day, month) in enumerate(zip(error_days, travel_months), start=1):
        s = (expected.merge(errors.loc[day].rename("error").reset_index(), on=SLOT)
                     .merge(travel.loc[month].rename("T_min").reset_index(), on=SLOT))
        # Scenario riders = forecast x (1 + error)
        s["demand"] = (s["expected_demand"] * (1 + s["error"])).clip(lower=0).round(1)
        s["scenario"], s["error_day"], s["travel_month"] = number, day, month
        scenarios.append(s)
    columns = ["week_start", "scenario"] + SLOT + ["demand", "T_min", "error_day", "travel_month"]
    return pd.concat(scenarios)[columns].sort_values(["week_start", "scenario"], kind="stable")


def main() -> None:
    features = pd.read_csv(PROCESSED_DIR / "features.csv", parse_dates=["service_date"])
    forecast = pd.read_csv(ML_DIR / "test_predictions.csv", parse_dates=["service_date"])
    forecast = forecast.merge(features[SLOT + ["service_date", "holiday_impact"]], on=SLOT + ["service_date"])
    n_slots = features.groupby(SLOT).ngroups

    weeks = pick_planning_weeks(forecast, n_slots)
    log.info("Planning weeks start on: %s", ", ".join(f"{w:%d %b %Y}" for w in weeks))
    expected = expected_demand(forecast, weeks)

    errors = error_table(pd.read_csv(ML_DIR / "validation_residuals.csv"))
    travel = travel_time_table(pd.read_csv(PROCESSED_DIR / "travel_times_by_block.csv"))
    log.info("Sampling from %d validation weekdays and %d training months", len(errors), len(travel))
    scenarios = build_scenarios(expected, errors, travel)

    expected.round({"expected_demand": 1}).to_csv(PROCESSED_DIR / "expected_demand.csv", index=False)
    scenarios.to_csv(PROCESSED_DIR / "scenarios.csv", index=False)
    log.info("Saved %d scenarios x %d weeks x %d slots (%d rows) to scenarios.csv",
             N_SCENARIOS, len(weeks), n_slots, len(scenarios))
