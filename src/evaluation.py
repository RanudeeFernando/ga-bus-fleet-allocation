"""
Runs the genetic algorithms on every planning week and scores the plans on the real days.

Strategies:
- MTA baseline: the buses MTA runs now
- Deterministic GA: sees only the forecast
- Scenario-based GA: sees the 30 scenarios
- NSGA-II: finds trade-off plans from the same 30 scenarios

Outputs (results/ga):
- plans.csv: best plan of every run
- convergence.csv: best fitness after each generation of every GA run
- tradeoff.csv: NSGA-II trade-off plans
- run_times.csv: seconds taken by every run
- forecast_test.csv: saving when the GA plans with different forecasts
- assumption_test.csv: saving when an assumption is changed
- risk_test.csv: planned costs with different risk weights
- settings_test.csv: fitness with different GA settings
"""
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src import fitness, ga

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "ga"

# The main week gets the most runs, and the other weeks check that the results hold
MAIN_WEEK = "2026-09-14"
RUNS_MAIN_WEEK = 30
RUNS_OTHER_WEEKS = 5
RUNS_NSGA2 = 5

MTA, DETERMINISTIC, SCENARIO, NSGA2 = "MTA baseline", "Deterministic GA", "Scenario-based GA", "NSGA-II"

# Forecasts compared with the deterministic GA
FORECASTS = ["Seasonal naive", "LightGBM", "Perfect forecast"]
RUNS_FORECAST_TEST = 5

# The tests below use the scenario-based GA on the main week, with the same seeds
RUNS_PER_TEST = 3

# Values tested for each assumption
ASSUMPTIONS = {
    "FARE_EVASION": [0.0, 0.45, 0.49],
    "PEAK_LOAD_FACTOR": [1.0, 1.5, 2.0, 2.5],
    "BUS_CAPACITY": [40, 54, 85],
}
RISK_WEIGHTS = [0, 0.25, 0.5, 0.75, 1]

# GA settings tested: crossover rate, mutation rate, population and generations
RATES = [(crossover, mutation, 200, 400) for crossover in (0.6, 0.8, 0.9) for mutation in (0.1, 0.3, 0.5)]
SIZES = [(0.9, 0.3, population, 400) for population in (50, 100, 400)] + [(0.9, 0.3, 200, 800)]
SETTINGS = RATES + SIZES

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def one_run(job: tuple[str, str, int]) -> tuple:
    """Run one strategy for one planning week and seed, and time it."""
    week, strategy, seed = job
    slots, cost = fitness.load_week(week, use_scenarios=strategy != DETERMINISTIC)
    start = time.perf_counter()
    result = (ga.run_nsga2 if strategy == NSGA2 else ga.run_ga)(slots, cost, seed)
    return job, result, time.perf_counter() - start


def forecast_run(job: tuple[str, str, int]) -> dict:
    """Run the deterministic GA with one forecast and return its saving on the real days."""
    week, forecast, seed = job
    slots, cost = fitness.load_week(week, use_scenarios=False)
    actual = real_days(week)

    if forecast != "LightGBM":
        # Last week's riders, or the riders that really came
        features = pd.read_csv(PROCESSED_DIR / "features.csv", parse_dates=["service_date"])
        days = features[features["service_date"].isin(pd.date_range(week, periods=5))]
        column = "lag_7" if forecast == "Seasonal naive" else "boardings"
        order = pd.MultiIndex.from_frame(slots[["route", "block"]])
        riders = days.groupby(["route", "block"])[column].mean().loc[order]
        block_hours = pd.read_csv(PROCESSED_DIR / "time_blocks.csv").set_index("block")["hours"]
        # The perfect forecast also knows the real round-trip times
        times = slots["T_median"].to_numpy() if forecast == "Seasonal naive" else actual.round_trip_min
        cost = fitness.BusPlanCost(slots, block_hours, riders.to_numpy(), times)

    plan, _ = ga.run_ga(slots, cost, seed)
    return {"week_start": week, "forecast": forecast, "seed": seed, **compare_with_mta(slots, actual, plan)}


def assumption_run(job: tuple[str, float, int]) -> dict:
    """Run the scenario-based GA for the main week with one assumption changed."""
    name, value, seed = job
    original = getattr(fitness, name)
    setattr(fitness, name, value)
    slots, cost = fitness.load_week(MAIN_WEEK)
    plan, _ = ga.run_ga(slots, cost, seed)
    result = compare_with_mta(slots, real_days(MAIN_WEEK), plan)
    setattr(fitness, name, original)
    return {"assumption": name, "value": value, "seed": seed, **result}


def risk_run(job: tuple[float, int]) -> dict:
    """Run the scenario-based GA with one risk weight and return its planned costs."""
    weight, seed = job
    original = fitness.RISK_WEIGHT
    fitness.RISK_WEIGHT = weight
    slots, cost = fitness.load_week(MAIN_WEEK)
    plan, _ = ga.run_ga(slots, cost, seed)
    fitness.RISK_WEIGHT = original

    # Average of the 30 scenarios and of the worst 3
    costs = np.sort(sum(cost.passenger_costs(plan))[0])
    n_worst = round(fitness.WORST_SHARE * len(costs))
    return {"risk_weight": weight, "seed": seed, "average": costs.mean(), "worst": costs[-n_worst:].mean()}


def settings_run(job: tuple[float, float, int, int, int]) -> dict:
    """Run the scenario-based GA with other settings and return its final fitness."""
    crossover, mutation, population, generations, seed = job
    original = ga.CROSSOVER_RATE, ga.MUTATION_RATE, ga.POPULATION
    ga.CROSSOVER_RATE, ga.MUTATION_RATE, ga.POPULATION = crossover, mutation, population
    slots, cost = fitness.load_week(MAIN_WEEK)
    _, history = ga.run_ga(slots, cost, seed, generations)
    ga.CROSSOVER_RATE, ga.MUTATION_RATE, ga.POPULATION = original
    return {"crossover": crossover, "mutation": mutation, "population": population, "generations": generations,
            "seed": seed, "fitness": history[-1]}


def compare_with_mta(slots: pd.DataFrame, actual: fitness.BusPlanCost, plan: np.ndarray) -> dict:
    """Return the passenger cost of MTA's plan and the GA's plan on the real days."""
    mta_plan = ga.Limits(slots, actual.hours, limit_bus_hours=True).mta_plan
    mta_cost, ga_cost = (sum(actual.passenger_costs(np.array(p))).mean() for p in (mta_plan, plan))
    return {"mta_cost": mta_cost, "ga_cost": ga_cost, "saving_%": 100 * (1 - ga_cost / mta_cost)}


def slot_names(slots: pd.DataFrame) -> list[str]:
    """Return a name for every gene, such as B1|am_peak."""
    return (slots["route"] + "|" + slots["block"]).tolist()


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    weeks = sorted(pd.read_csv(PROCESSED_DIR / "expected_demand.csv")["week_start"].unique())

    # Every run of the two GAs and NSGA-II
    jobs = [(week, strategy, seed) for week in weeks for strategy in (DETERMINISTIC, SCENARIO)
            for seed in range(1, (RUNS_MAIN_WEEK if week == MAIN_WEEK else RUNS_OTHER_WEEKS) + 1)]
    jobs += [(week, NSGA2, seed) for week in weeks for seed in range(1, RUNS_NSGA2 + 1)]

    # Runs that test the forecast, the assumptions and the GA settings
    forecast_jobs = [(week, name, seed) for week in weeks for name in FORECASTS
                     for seed in range(1, RUNS_FORECAST_TEST + 1)]
    assumption_jobs = [(name, value, seed) for name, values in ASSUMPTIONS.items() for value in values
                       for seed in range(1, RUNS_PER_TEST + 1)]
    risk_jobs = [(weight, seed) for weight in RISK_WEIGHTS for seed in range(1, RUNS_PER_TEST + 1)]
    settings_jobs = [(*setting, seed) for setting in SETTINGS for seed in range(1, RUNS_PER_TEST + 1)]

    plans, convergence, tradeoff, run_times = [], [], [], []
    for week in weeks:
        slots, cost = fitness.load_week(week)
        names = slot_names(slots)
        mta_plan = ga.Limits(slots, cost.hours, limit_bus_hours=True).mta_plan
        plans.append({"week_start": week, "strategy": MTA, "seed": 0, **dict(zip(names, mta_plan))})

    workers = max(1, (os.cpu_count() or 2) - 1)
    log.info("Starting %d GA and NSGA-II runs on %d processor cores", len(jobs), workers)
    with ProcessPoolExecutor(workers) as pool:
        for done, ((week, strategy, seed), result, seconds) in enumerate(pool.map(one_run, jobs), start=1):
            key = {"week_start": week, "strategy": strategy, "seed": seed}
            run_times.append({**key, "seconds": seconds})
            if strategy == NSGA2:
                mta_cost = cost.running_cost(np.array(mta_plan))[0]
                # Best service for MTA's running cost or less
                affordable = result[result["running_cost"] <= mta_cost]
                plan = affordable["plan"].iloc[-1]
                tradeoff.append(result.drop(columns="plan").assign(**key))
            else:
                plan, history = result
                history = pd.DataFrame({"generation": range(1, len(history) + 1), "fitness": history})
                convergence.append(history.assign(**key))
            plans.append({**key, **dict(zip(names, plan))})
            if done % 10 == 0:
                log.info("%d of %d runs finished", done, len(jobs))

        log.info("Starting %d test runs", sum(map(len, (forecast_jobs, assumption_jobs, risk_jobs, settings_jobs))))
        forecast_test = pd.DataFrame(pool.map(forecast_run, forecast_jobs))
        assumption_test = pd.DataFrame(pool.map(assumption_run, assumption_jobs))
        risk_test = pd.DataFrame(pool.map(risk_run, risk_jobs))
        settings_test = pd.DataFrame(pool.map(settings_run, settings_jobs))

    run_times = pd.DataFrame(run_times)
    for strategy in (DETERMINISTIC, SCENARIO, NSGA2):
        seconds = run_times.loc[run_times["strategy"] == strategy, "seconds"]
        log.info("%s: %d runs, %.1f seconds per run, %.1f minutes in total",
                 strategy, len(seconds), seconds.mean(), seconds.sum() / 60)

    run_times.round(2).to_csv(RESULTS_DIR / "run_times.csv", index=False)
    pd.DataFrame(plans).to_csv(RESULTS_DIR / "plans.csv", index=False)
    pd.concat(convergence).round(1).to_csv(RESULTS_DIR / "convergence.csv", index=False)
    pd.concat(tradeoff).round(1).to_csv(RESULTS_DIR / "tradeoff.csv", index=False)
    forecast_test.round(2).to_csv(RESULTS_DIR / "forecast_test.csv", index=False)
    assumption_test.round(2).to_csv(RESULTS_DIR / "assumption_test.csv", index=False)
    risk_test.round(2).to_csv(RESULTS_DIR / "risk_test.csv", index=False)
    settings_test.round(2).to_csv(RESULTS_DIR / "settings_test.csv", index=False)
    log.info("Saved all GA results to %s", RESULTS_DIR)


def real_days(week: str) -> fitness.BusPlanCost:
    """Return a cost calculator that uses the real ridership and round-trip times of one week."""
    slots, planned = fitness.load_week(week)
    order = pd.MultiIndex.from_frame(slots[["route", "block"]])
    demand = pd.read_csv(PROCESSED_DIR / "demand_by_block.csv", parse_dates=["service_date"])
    demand = demand[demand["service_date"].isin(pd.date_range(week, periods=5))]
    ridership = demand.pivot(index="service_date", columns=["route", "block"], values="boardings")[order]
    travel = pd.read_csv(PROCESSED_DIR / "travel_times_by_block.csv")
    travel = travel[travel["month"] == week[:7]].set_index(["route", "block"])["T_min"].loc[order]
    block_hours = pd.read_csv(PROCESSED_DIR / "time_blocks.csv").set_index("block")["hours"]
    return fitness.BusPlanCost(slots, block_hours, ridership.to_numpy(), travel.to_numpy())


def score_plans(plans: pd.DataFrame) -> pd.DataFrame:
    """Return the costs and service of every plan on the real days, averaged over the five weekdays."""
    rows = []
    for week, group in plans.groupby("week_start"):
        slots, planned = fitness.load_week(week)
        actual = real_days(week)
        array = group[slot_names(slots)].to_numpy()
        waiting, left_behind = actual.passenger_costs(array)
        rows.append(group[["week_start", "strategy", "seed"]].assign(
            bus_hours=(array * actual.hours).sum(axis=1),
            running_cost=actual.running_cost(array),
            fitness=planned.passenger_cost(array),
            passenger_cost=(waiting + left_behind).mean(axis=1),
            worst_day_cost=(waiting + left_behind).max(axis=1),
            avg_wait_min=waiting.mean(axis=1) / fitness.WAIT_VALUE * 60 / actual.riders.sum(axis=1).mean(),
            left_behind_cost=left_behind.mean(axis=1)))
    return pd.concat(rows, ignore_index=True)
