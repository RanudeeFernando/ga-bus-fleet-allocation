"""
Works out the cost of a bus plan in dollars per weekday, where lower is better.

A plan is 90 whole numbers: the buses on each route in each time block.

Costs:
- Running cost: buses x hours x cost per bus-hour
- Waiting cost: riders x half the gap between buses x value of waiting time
- Left-behind cost: riders who do not fit on the bus x one full gap x value of waiting time

Passenger cost is the waiting cost plus the left-behind cost. The GA minimises it within MTA's
bus-hours. NSGA-II minimises the running cost and the passenger cost together.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"

# Cost of one bus-hour in dollars (National Transit Database, 2025)
COST_PER_BUS_HOUR = 310.97

# Value of one hour of waiting in dollars (US DOT, twice the personal travel time value)
WAIT_VALUE = 38.80

# Average bus trip in miles (National Transit Database, 2025)
AVG_TRIP_MILES = 1.87

# Most riders on a standard bus (MTA peak loading guideline)
BUS_CAPACITY = 54

# Share of bus riders who do not pay (MTA estimate, Q2 2026)
FARE_EVASION = 0.49

# Assumption: paid rest time at the end of a trip, as a share of the running time
LAYOVER = 0.10

# Assumption: the busiest point has 1.5 times the average load
PEAK_LOAD_FACTOR = 1.5

# Assumption: half the fitness is the average scenario and half is the worst scenarios
RISK_WEIGHT = 0.5

# Assumption: the worst scenarios are the worst 10% (3 of 30)
WORST_SHARE = 0.10


class BusPlanCost:
    """
    Works out the costs of bus plans for one planning week.

    Ridership and round-trip times have one row per scenario and one column per slot.
    """

    def __init__(self, slots: pd.DataFrame, block_hours: pd.Series,
                 ridership: np.ndarray, round_trip_min: np.ndarray):
        self.hours = slots["block"].astype(str).map(block_hours).to_numpy(float)
        # Share of the route that an average rider travels
        self.on_board_share = np.minimum(1, AVG_TRIP_MILES / slots["route_miles"].to_numpy(float))
        # The data counts paying riders only, so add the riders who do not pay
        self.riders = np.atleast_2d(ridership) / (1 - FARE_EVASION)
        self.round_trip_min = np.atleast_2d(round_trip_min)

    def running_cost(self, plans: np.ndarray) -> np.ndarray:
        """Return the running cost of each plan, which is the same in every scenario."""
        return (np.atleast_2d(plans) * self.hours).sum(axis=1) * (1 + LAYOVER) * COST_PER_BUS_HOUR

    def slot_costs(self, plans: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the waiting and left-behind costs of each plan, scenario and slot."""
        # Gap between buses = round-trip time / number of buses
        buses = np.atleast_2d(plans)[:, None, :]
        gap_hours = self.round_trip_min / buses / 60

        # Riders wait half a gap on average
        waiting = self.riders * gap_hours / 2 * WAIT_VALUE

        # Riders on the bus at its busiest point
        one_way_trips = 2 * self.hours / gap_hours
        busiest_load = self.riders / one_way_trips * self.on_board_share * PEAK_LOAD_FACTOR

        # Riders above the bus capacity wait one more full gap
        left_behind = np.maximum(0, busiest_load - BUS_CAPACITY) * one_way_trips
        return waiting, left_behind * gap_hours * WAIT_VALUE

    def passenger_costs(self, plans: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the waiting and left-behind costs of each plan and scenario, summed over the 90 slots."""
        waiting, left_behind = self.slot_costs(plans)
        return waiting.sum(axis=2), left_behind.sum(axis=2)

    def passenger_cost(self, plans: np.ndarray) -> np.ndarray:
        """Return the GA's fitness: a mix of the average scenario and the worst scenarios."""
        # Total cost of each scenario, sorted from best to worst
        per_scenario = np.sort(sum(self.passenger_costs(plans)), axis=1)

        # Average of all scenarios and average of the worst 3
        n_worst = max(1, round(WORST_SHARE * per_scenario.shape[1]))
        average, worst = per_scenario.mean(axis=1), per_scenario[:, -n_worst:].mean(axis=1)
        return (1 - RISK_WEIGHT) * average + RISK_WEIGHT * worst


def load_week(week_start: str, use_scenarios: bool = True) -> tuple[pd.DataFrame, BusPlanCost]:
    """Return the slots and the cost calculator for one planning week."""
    slots = pd.read_csv(PROCESSED_DIR / "slots.csv")
    block_hours = pd.read_csv(PROCESSED_DIR / "time_blocks.csv").set_index("block")["hours"]
    order = pd.MultiIndex.from_frame(slots[["route", "block"]])

    if use_scenarios:
        # Scenario-based GA: 30 scenarios of ridership and round-trip times
        scenarios = pd.read_csv(PROCESSED_DIR / "scenarios.csv")
        scenarios = scenarios[scenarios["week_start"] == week_start]
        table = scenarios.pivot(index="scenario", columns=["route", "block"], values=["demand", "T_min"])
        ridership = table["demand"][order].to_numpy()
        round_trip_min = table["T_min"][order].to_numpy()
    else:
        # Deterministic GA: only the forecast and the typical round-trip times
        expected = pd.read_csv(PROCESSED_DIR / "expected_demand.csv")
        expected = expected[expected["week_start"] == week_start].set_index(["route", "block"])
        ridership = expected["expected_demand"].loc[order].to_numpy()
        round_trip_min = slots["T_median"].to_numpy()
    return slots, BusPlanCost(slots, block_hours, ridership, round_trip_min)
