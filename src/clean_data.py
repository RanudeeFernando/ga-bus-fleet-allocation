"""
Turns the raw data into clean tables for the forecast and the GA.

Inputs:
- hourly_ridership_selected.csv: riders per route and hour
- travel_times_selected.csv: travel times between stops
- selected_routes.csv: the 15 routes from notebook 01
- time_blocks.csv: the 6 time blocks from notebook 02

Outputs:
- demand_by_block.csv: riders per route, day and block
- travel_times_by_block.csv: round-trip time and MTA buses per route, month and block
- slots.csv: the 90 genes, with the lowest and highest number of buses for each

The cleaning rules come from 02_eda.ipynb.
"""
import calendar
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

# Last training month
TRAIN_END = "2026-04"

# Gene range: half to double the buses MTA runs
GENE_MIN_FACTOR = 0.5
GENE_MAX_FACTOR = 2.0

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def load_time_blocks() -> tuple[pd.DataFrame, dict[int, str]]:
    """Load the time blocks and match each hour of the day to its block."""
    blocks = pd.read_csv(PROCESSED_DIR / "time_blocks.csv")
    hour_to_block = {}
    for row in blocks.itertuples():
        for i in range(row.hours):
            hour_to_block[(row.start_hour + i) % 24] = row.block
    return blocks, hour_to_block


def load_routes() -> pd.Series:
    """Load the names of the selected routes."""
    return pd.read_csv(PROCESSED_DIR / "selected_routes.csv")["route"]


def clean_demand(blocks: pd.DataFrame, hour_to_block: dict[int, str]) -> pd.DataFrame:
    """
    Add up the riders per route, day and block.

    A day runs from 06:00 to 06:00, so the hours after midnight belong to the night before.
    """
    hourly = pd.read_csv(RAW_DIR / "hourly_ridership_selected.csv")
    hourly["timestamp"] = pd.to_datetime(hourly["transit_timestamp"])
    hourly = hourly.rename(columns={"bus_route": "route"})
    hourly = hourly[hourly["route"].isin(load_routes())]

    # Mark days with no riders on any route as missing
    calendar_day = hourly["timestamp"].dt.normalize()
    daily_total = hourly.groupby(calendar_day)["ridership"].transform("sum")
    outages = sorted(calendar_day[daily_total == 0].dt.strftime("%Y-%m-%d").unique())
    hourly.loc[daily_total == 0, "ridership"] = np.nan
    log.info("Outage days set to missing: %s", outages)

    # Start each day at 06:00 and add the block name
    day_start = int(blocks["start_hour"].iloc[0])
    hourly["service_date"] = (hourly["timestamp"] - pd.Timedelta(hours=day_start)).dt.normalize()
    hourly["block"] = hourly["timestamp"].dt.hour.map(hour_to_block)

    # Add up the riders, leaving a block missing if any of its hours is missing
    demand = (hourly.groupby(["route", "service_date", "block"])
              .agg(boardings=("ridership", lambda x: x.sum() if x.notna().all() else np.nan),
                   hours=("ridership", "size"))
              .reset_index())
    # Remove blocks cut off by the end of the data
    expected_hours = demand["block"].map(blocks.set_index("block")["hours"])
    demand = demand[demand["hours"] == expected_hours].drop(columns="hours")

    demand["block"] = pd.Categorical(demand["block"], categories=blocks["block"], ordered=True)
    demand = demand.sort_values(["route", "service_date", "block"]).reset_index(drop=True)
    log.info("Demand: %d rows (%d routes, %d service days, %d missing)",
             len(demand), demand["route"].nunique(), demand["service_date"].nunique(),
             demand["boardings"].isna().sum())
    return demand


def route_length(group: pd.DataFrame) -> float:
    """Return the route length in miles, from the first stop to the last."""
    seg = group.groupby(["timepoint_stop_id", "next_timepoint_stop_id"])["road_distance"].agg(["median", "size"])
    # Ignore rare segments
    seg = seg[seg["size"] >= 0.02 * seg["size"].max()]

    # Link each stop to the stops that follow it
    nxt = {}
    for (a, b), row in seg.iterrows():
        nxt.setdefault(a, []).append((b, row["median"]))

    def longest(stop, visited):
        """Return the longest distance that can be travelled from a stop."""
        options = [d + longest(b, visited | {stop}) for b, d in nxt.get(stop, []) if b not in visited]
        return max(options, default=0.0)

    return max(longest(a, frozenset()) for a in nxt)


def weekdays_in_month(year: int, month: int, day_name: str) -> int:
    """Count how many times a weekday, such as Monday, occurs in a month."""
    target = WEEKDAYS.index(day_name)
    return sum(1 for week in calendar.monthcalendar(year, month) if week[target] != 0)


def clean_travel_times(blocks: pd.DataFrame, hour_to_block: dict[int, str]) -> pd.DataFrame:
    """
    Work out the weekday round-trip time and the number of MTA buses per route, month and block.

    Round-trip time = route length / average speed, added up for both directions.
    MTA buses = total minutes driven by all buses in an hour / 60.
    """
    # Keep the selected routes on weekdays, without School trips
    seg = pd.read_csv(RAW_DIR / "travel_times_selected.csv")
    seg = seg[seg["route_id"].isin(load_routes()) & (seg["route_type"] != "School")
              & seg["day_of_week"].isin(WEEKDAYS)].copy()
    lengths = seg.groupby(["route_id", "direction"]).apply(route_length).rename("length_miles")

    # Total distance and time driven by all buses in each hour
    key = ["route_id", "direction", "year", "month", "day_of_week", "hour_of_day"]
    seg["trip_miles"] = seg["road_distance"] * seg["bus_trip_count"]
    seg["trip_minutes"] = seg["average_travel_time"] * seg["bus_trip_count"]

    cell = seg.groupby(key)[["trip_miles", "trip_minutes"]].sum()

    # Average speed and one-way time
    cell["mph"] = cell["trip_miles"] / (cell["trip_minutes"] / 60)
    cell = cell.join(lengths, on=["route_id", "direction"]).reset_index()
    cell["one_way_min"] = cell["length_miles"] / cell["mph"] * 60

    # MTA buses: the data covers a whole month, so divide by the number of days
    n_days = cell.apply(lambda r: weekdays_in_month(r["year"], r["month"], r["day_of_week"]), axis=1)
    cell["mta_buses"] = cell["trip_minutes"] / n_days / 60

    # Add up both directions, keeping only hours with data for each
    n_dirs = seg.groupby("route_id")["direction"].nunique()
    hour_key = ["route_id", "year", "month", "day_of_week", "hour_of_day"]
    hourly = cell.groupby(hour_key).agg(T_min=("one_way_min", "sum"), dirs=("direction", "size"),
                                        mta_buses=("mta_buses", "sum")).reset_index()
    hourly = hourly[hourly["dirs"] == hourly["route_id"].map(n_dirs)]
    hourly["block"] = hourly["hour_of_day"].map(hour_to_block)

    # Average the hours in each block
    travel = (hourly.groupby(["route_id", "year", "month", "block"])
              .agg(T_min=("T_min", "mean"), mta_buses=("mta_buses", "mean"))
              .reset_index().rename(columns={"route_id": "route"}))
    travel["month"] = pd.PeriodIndex.from_fields(year=travel["year"], month=travel["month"], freq="M").astype(str)
    # Average length of the two directions
    travel["route_miles"] = travel["route"].map(lengths.groupby("route_id").mean())
    travel = travel.drop(columns="year")[["route", "month", "block", "T_min", "mta_buses", "route_miles"]].round(2)
    travel["block"] = pd.Categorical(travel["block"], categories=blocks["block"], ordered=True)
    travel = travel.sort_values(["route", "month", "block"]).reset_index(drop=True)
    log.info("Travel times: %d rows (%d routes, %d months)",
             len(travel), travel["route"].nunique(), travel["month"].nunique())
    return travel


def build_slots(travel: pd.DataFrame, blocks: pd.DataFrame) -> pd.DataFrame:
    """Build one row per gene (route and block), using training months only."""
    train = travel[travel["month"] <= TRAIN_END]
    slots = train.groupby(["route", "block"]).agg(
        T_median=("T_min", "median"),
        T_p10=("T_min", lambda x: x.quantile(0.1)),
        T_p90=("T_min", lambda x: x.quantile(0.9)),
        mta_buses=("mta_buses", "median"),
        route_miles=("route_miles", "first"),
    ).reset_index()

    # Lowest and highest number of buses the GA can choose
    slots["gene_min"] = slots["mta_buses"].apply(lambda b: max(1, math.floor(GENE_MIN_FACTOR * b)))
    slots["gene_max"] = slots["mta_buses"].apply(lambda b: max(2, math.ceil(GENE_MAX_FACTOR * b)))

    # Sort by route and block, the order of the genes in the chromosome
    routes = load_routes()
    slots["route"] = pd.Categorical(slots["route"], categories=routes, ordered=True)
    slots["block"] = pd.Categorical(slots["block"], categories=blocks["block"], ordered=True)
    slots = slots.sort_values(["route", "block"]).reset_index(drop=True).round(2)
    if len(slots) != len(routes) * len(blocks):
        log.warning("Expected %d slots, got %d", len(routes) * len(blocks), len(slots))
    log.info("Slots: %d genes, gene ranges from %d to %d buses",
             len(slots), slots["gene_min"].min(), slots["gene_max"].max())
    return slots


def main() -> None:
    blocks, hour_to_block = load_time_blocks()

    demand = clean_demand(blocks, hour_to_block)
    demand.to_csv(PROCESSED_DIR / "demand_by_block.csv", index=False)
    log.info("Saved demand_by_block.csv to %s", PROCESSED_DIR)

    travel = clean_travel_times(blocks, hour_to_block)
    travel.to_csv(PROCESSED_DIR / "travel_times_by_block.csv", index=False)
    log.info("Saved travel_times_by_block.csv to %s", PROCESSED_DIR)

    slots = build_slots(travel, blocks)
    slots.to_csv(PROCESSED_DIR / "slots.csv", index=False)
    log.info("Saved slots.csv to %s", PROCESSED_DIR)
