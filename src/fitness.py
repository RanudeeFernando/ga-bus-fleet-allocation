"""Cost of a bus plan, in dollars per weekday (lower is better).

A plan is 90 whole numbers: buses on each route in each time block, in the order of slots.csv.
Its costs, worked out in every scenario:

    running cost       buses x hours x cost per bus-hour
    waiting cost       riders x half the gap between buses x value of waiting time
    left-behind cost   riders who do not fit on the bus x one full gap x value of waiting time

Passenger cost = waiting cost + left-behind cost. It is the GA's fitness, with MTA's
bus-hours as a limit. NSGA-II minimises running cost and passenger cost together.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"

# Published values
COST_PER_BUS_HOUR = 293.39     # $, NYC Transit bus, National Transit Database 2024
WAIT_VALUE = 38.80             # $ per hour of waiting, US DOT (twice the personal travel time value)
AVG_TRIP_MILES = 1.85          # average bus trip, National Transit Database 2024
BUS_CAPACITY = 54              # MTA peak loading guideline, standard bus
FARE_EVASION = 0.49            # share of bus riders who do not pay, MTA estimate for Q2 2026

# Our assumptions
LAYOVER = 0.10                 # paid rest time at the end of a trip, as a share of running time
PEAK_LOAD_FACTOR = 1.5         # busiest point and direction compared with the average load
RISK_WEIGHT = 0.5              # 0 = only the average scenario matters, 1 = only the worst ones
WORST_SHARE = 0.10             # the worst 10% of scenarios (3 of 30)


class BusPlanCost:
    """Costs of bus plans for one planning week.

    ridership and round_trip_min have one row per scenario and one column per slot.
    """

    def __init__(self, slots: pd.DataFrame, block_hours: pd.Series,
                 ridership: np.ndarray, round_trip_min: np.ndarray):
        self.hours = slots["block"].astype(str).map(block_hours).to_numpy(float)
        self.on_board_share = np.minimum(1, AVG_TRIP_MILES / slots["route_miles"].to_numpy(float))
        self.riders = np.atleast_2d(ridership) / (1 - FARE_EVASION)     # the data counts paying riders only
        self.round_trip_min = np.atleast_2d(round_trip_min)

    def running_cost(self, plans: np.ndarray) -> np.ndarray:
        """One value per plan (the same in every scenario)."""
        return (np.atleast_2d(plans) * self.hours).sum(axis=1) * (1 + LAYOVER) * COST_PER_BUS_HOUR

    def slot_costs(self, plans: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Waiting cost and left-behind cost per plan, scenario and slot."""
        buses = np.atleast_2d(plans)[:, None, :]
        gap_hours = self.round_trip_min / buses / 60
        waiting = self.riders * gap_hours / 2 * WAIT_VALUE

        one_way_trips = 2 * self.hours / gap_hours
        busiest_load = self.riders / one_way_trips * self.on_board_share * PEAK_LOAD_FACTOR
        left_behind = np.maximum(0, busiest_load - BUS_CAPACITY) * one_way_trips
        return waiting, left_behind * gap_hours * WAIT_VALUE

    def passenger_costs(self, plans: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Waiting cost and left-behind cost, one row per plan and one column per scenario."""
        waiting, left_behind = self.slot_costs(plans)
        return waiting.sum(axis=2), left_behind.sum(axis=2)

    def passenger_cost(self, plans: np.ndarray) -> np.ndarray:
        """The GA's fitness, one value per plan: a mix of the average scenario and the
        average of the worst scenarios."""
        per_scenario = np.sort(sum(self.passenger_costs(plans)), axis=1)
        n_worst = max(1, round(WORST_SHARE * per_scenario.shape[1]))
        average, worst = per_scenario.mean(axis=1), per_scenario[:, -n_worst:].mean(axis=1)
        return (1 - RISK_WEIGHT) * average + RISK_WEIGHT * worst


def load_week(week_start: str, use_scenarios: bool = True) -> tuple[pd.DataFrame, BusPlanCost]:
    """Slots and cost calculator for one planning week, using either the 30 scenarios or
    only the forecast with typical round-trip times (for the deterministic GA)."""
    slots = pd.read_csv(PROCESSED_DIR / "slots.csv")
    block_hours = pd.read_csv(PROCESSED_DIR / "time_blocks.csv").set_index("block")["hours"]
    order = pd.MultiIndex.from_frame(slots[["route", "block"]])

    if use_scenarios:
        scenarios = pd.read_csv(PROCESSED_DIR / "scenarios.csv")
        scenarios = scenarios[scenarios["week_start"] == week_start]
        table = scenarios.pivot(index="scenario", columns=["route", "block"], values=["demand", "T_min"])
        ridership = table["demand"][order].to_numpy()
        round_trip_min = table["T_min"][order].to_numpy()
    else:
        expected = pd.read_csv(PROCESSED_DIR / "expected_demand.csv")
        expected = expected[expected["week_start"] == week_start].set_index(["route", "block"])
        ridership = expected["expected_demand"].loc[order].to_numpy()
        round_trip_min = slots["T_median"].to_numpy()
    return slots, BusPlanCost(slots, block_hours, ridership, round_trip_min)
