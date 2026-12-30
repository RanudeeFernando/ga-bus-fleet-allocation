"""Run every strategy on every planning week and score the plans on the real days.

Strategies:
    MTA baseline        the buses MTA runs now
    Deterministic GA    GA that sees only the forecast
    Scenario-based GA   GA that sees the 30 scenarios
    NSGA-II             trade-off plans from the same 30 scenarios
    Benchmark           step-by-step method, to show how close the GA gets to the best plan

Output (results/ga/):
    plans.csv           best plan of every run (one column per route and block)
    convergence.csv     best fitness after each generation of every GA run
    tradeoff.csv        NSGA-II trade-off plans
    run_times.csv       seconds taken by every run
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

MAIN_WEEK = "2026-09-14"       # gets all the runs; the other weeks are a check that results hold
RUNS_MAIN_WEEK = 30
RUNS_OTHER_WEEKS = 5
RUNS_NSGA2 = 5

MTA, DETERMINISTIC, SCENARIO, NSGA2, BENCHMARK = (
    "MTA baseline", "Deterministic GA", "Scenario-based GA", "NSGA-II", "Benchmark")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def benchmark_plan(slots: pd.DataFrame, cost: fitness.BusPlanCost) -> np.ndarray:
    """Start from the fewest buses allowed and keep adding the bus that cuts the average
    passenger cost most per bus-hour, until a limit stops it."""
    limits = ga.Limits(slots, cost.hours, limit_bus_hours=True)
    plan, high = np.array(limits.low), np.array(limits.high)
    while True:
        now, with_one_more = (sum(cost.slot_costs(p)).mean(axis=(0, 1)) for p in (plan, plan + 1))
        saving = (now - with_one_more) / cost.hours
        blocked = (plan >= high) | (limits.used_hours(plan) + cost.hours > limits.bus_hours)
        for block in limits.slots_in_block:
            if plan[block].sum() >= limits.fleet:
                blocked[block] = True
        if blocked.all():
            return plan
        plan[np.where(blocked, -np.inf, saving).argmax()] += 1


def one_run(job: tuple[str, str, int]) -> tuple:
    """One strategy, planning week and seed, with the seconds it took."""
    week, strategy, seed = job
    slots, cost = fitness.load_week(week, use_scenarios=strategy != DETERMINISTIC)
    start = time.perf_counter()
    result = (ga.run_nsga2 if strategy == NSGA2 else ga.run_ga)(slots, cost, seed)
    return job, result, time.perf_counter() - start


def slot_names(slots: pd.DataFrame) -> list[str]:
    return (slots["route"] + "|" + slots["block"]).tolist()


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    weeks = sorted(pd.read_csv(PROCESSED_DIR / "expected_demand.csv")["week_start"].unique())
    jobs = [(week, strategy, seed) for week in weeks for strategy in (DETERMINISTIC, SCENARIO)
            for seed in range(1, (RUNS_MAIN_WEEK if week == MAIN_WEEK else RUNS_OTHER_WEEKS) + 1)]
    jobs += [(week, NSGA2, seed) for week in weeks for seed in range(1, RUNS_NSGA2 + 1)]

    plans, convergence, tradeoff, run_times = [], [], [], []
    for week in weeks:
        slots, cost = fitness.load_week(week)
        names = slot_names(slots)
        mta_plan = ga.Limits(slots, cost.hours, limit_bus_hours=True).mta_plan
        start = time.perf_counter()
        step_by_step = benchmark_plan(slots, cost)
        run_times.append({"week_start": week, "strategy": BENCHMARK, "seed": 0, "seconds": time.perf_counter() - start})
        for strategy, plan in ((MTA, mta_plan), (BENCHMARK, step_by_step)):
            plans.append({"week_start": week, "strategy": strategy, "seed": 0, **dict(zip(names, plan))})

    workers = max(1, (os.cpu_count() or 2) - 1)
    log.info("Starting %d GA and NSGA-II runs on %d processor cores", len(jobs), workers)
    with ProcessPoolExecutor(workers) as pool:
        for done, ((week, strategy, seed), result, seconds) in enumerate(pool.map(one_run, jobs), start=1):
            key = {"week_start": week, "strategy": strategy, "seed": seed}
            run_times.append({**key, "seconds": seconds})
            if strategy == NSGA2:
                mta_cost = cost.running_cost(np.array(mta_plan))[0]
                affordable = result[result["running_cost"] <= mta_cost]
                plan = affordable["plan"].iloc[-1]             # best service for MTA's running cost or less
                tradeoff.append(result.drop(columns="plan").assign(**key))
            else:
                plan, history = result
                convergence.append(pd.DataFrame({"generation": range(1, len(history) + 1), "fitness": history}).assign(**key))
            plans.append({**key, **dict(zip(names, plan))})
            if done % 10 == 0:
                log.info("%d of %d runs finished", done, len(jobs))

    run_times = pd.DataFrame(run_times)
    for strategy in (DETERMINISTIC, SCENARIO, NSGA2):
        seconds = run_times.loc[run_times["strategy"] == strategy, "seconds"]
        log.info("%s: %d runs, %.1f seconds per run, %.1f minutes in total",
                 strategy, len(seconds), seconds.mean(), seconds.sum() / 60)

    run_times.round(2).to_csv(RESULTS_DIR / "run_times.csv", index=False)
    pd.DataFrame(plans).to_csv(RESULTS_DIR / "plans.csv", index=False)
    pd.concat(convergence).round(1).to_csv(RESULTS_DIR / "convergence.csv", index=False)
    pd.concat(tradeoff).round(1).to_csv(RESULTS_DIR / "tradeoff.csv", index=False)
    log.info("Saved plans.csv, convergence.csv, tradeoff.csv and run_times.csv to %s", RESULTS_DIR)


def real_days(week: str) -> fitness.BusPlanCost:
    """Cost calculator that uses what really happened: ridership on the five weekdays
    and that month's round-trip times."""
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
    """Costs and service of every plan on the real days, averaged over the five weekdays."""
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


if __name__ == "__main__":
    main()
