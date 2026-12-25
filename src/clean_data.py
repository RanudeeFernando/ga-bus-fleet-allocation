"""Turn the raw downloads into the clean tables used by the forecast model and the GA.

Inputs (data/raw/ and data/processed/):
    hourly_ridership_selected.csv   boardings per route per hour
    segment_speeds_selected.csv     average travel time per route segment
    selected_routes.csv             the 15 routes (notebook 01)
    time_blocks.csv                 the 6 time blocks (notebook 02)

Outputs (data/processed/):
    demand_by_block.csv             boardings per route, service day and block
    travel_times_by_block.csv       round-trip time T, MTA buses and route length per route, month and block
    slots.csv                       the 90 genes: typical T, MTA buses, route length and gene range

The cleaning rules are the ones explored in notebooks/02_eda.ipynb.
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

TRAIN_END = "2026-04"        # last training month; slot values use training months only
GENE_MIN_FACTOR = 0.5        # gene range = 0.5x to 2x the buses MTA runs in that slot
GENE_MAX_FACTOR = 2.0
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def load_time_blocks() -> tuple[pd.DataFrame, dict[int, str]]:
    """Time blocks and a lookup from hour of day (0-23) to block name."""
    blocks = pd.read_csv(PROCESSED_DIR / "time_blocks.csv")
    hour_to_block = {}
    for row in blocks.itertuples():
        for i in range(row.hours):
            hour_to_block[(row.start_hour + i) % 24] = row.block
    return blocks, hour_to_block


def load_routes() -> pd.Series:
    """Names of the selected routes, busiest first."""
    return pd.read_csv(PROCESSED_DIR / "selected_routes.csv")["route"]


def clean_demand(blocks: pd.DataFrame, hour_to_block: dict[int, str]) -> pd.DataFrame:
    """Boardings per route, service day and block.

    A service day starts at the first block (06:00), so 00:00-05:59 counts as the
    previous day's night block. Days with zero boardings on every route are data
    outages and become NaN; a block with any missing hour is NaN as a whole, so it is
    never a partial sum. The last night block (30 Nov 2026) is dropped because its
    early-morning hours fall after the end of the data.
    """
    hourly = pd.read_csv(RAW_DIR / "hourly_ridership_selected.csv")
    hourly["timestamp"] = pd.to_datetime(hourly["transit_timestamp"])
    hourly = hourly.rename(columns={"bus_route": "route"})
    hourly = hourly[hourly["route"].isin(load_routes())]

    calendar_day = hourly["timestamp"].dt.normalize()
    daily_total = hourly.groupby(calendar_day)["ridership"].transform("sum")
    outages = sorted(calendar_day[daily_total == 0].dt.strftime("%Y-%m-%d").unique())
    hourly.loc[daily_total == 0, "ridership"] = np.nan
    log.info("Outage days set to missing: %s", outages)

    day_start = int(blocks["start_hour"].iloc[0])
    hourly["service_date"] = (hourly["timestamp"] - pd.Timedelta(hours=day_start)).dt.normalize()
    hourly["block"] = hourly["timestamp"].dt.hour.map(hour_to_block)

    demand = (hourly.groupby(["route", "service_date", "block"])
              .agg(boardings=("ridership", lambda x: x.sum() if x.notna().all() else np.nan),
                   hours=("ridership", "size"))
              .reset_index())
    expected_hours = demand["block"].map(blocks.set_index("block")["hours"])
    demand = demand[demand["hours"] == expected_hours].drop(columns="hours")

    demand["block"] = pd.Categorical(demand["block"], categories=blocks["block"], ordered=True)
    demand = demand.sort_values(["route", "service_date", "block"]).reset_index(drop=True)
    log.info("Demand: %d rows (%d routes, %d service days, %d missing)",
             len(demand), demand["route"].nunique(), demand["service_date"].nunique(),
             demand["boardings"].isna().sum())
    return demand


def route_length(group: pd.DataFrame) -> float:
    """Length in miles of the longest chain of connected segments (the full route)."""
    seg = group.groupby(["timepoint_stop_id", "next_timepoint_stop_id"])["road_distance"].agg(["median", "size"])
    seg = seg[seg["size"] >= 0.02 * seg["size"].max()]          # ignore one-off oddities
    nxt = {}
    for (a, b), row in seg.iterrows():
        nxt.setdefault(a, []).append((b, row["median"]))

    def longest(stop, visited):
        options = [d + longest(b, visited | {stop}) for b, d in nxt.get(stop, []) if b not in visited]
        return max(options, default=0.0)

    return max(longest(a, frozenset()) for a in nxt)


def weekdays_in_month(year: int, month: int, day_name: str) -> int:
    """How many times a weekday (e.g. 'Monday') occurs in a month."""
    target = WEEKDAYS.index(day_name)
    return sum(1 for week in calendar.monthcalendar(year, month) if week[target] != 0)


def clean_travel_times(blocks: pd.DataFrame, hour_to_block: dict[int, str]) -> pd.DataFrame:
    """Weekday round-trip time T (minutes) and MTA buses in service per route, month and block.

    T = route length / trip-weighted average speed, per direction, summed over directions
    (one direction for loop routes). School trips are dropped.
    MTA buses = minutes that buses spend driving on all segments in an hour / 60. Each
    segment counts its own trips, so a trip that covers part of the route counts in part.
    """
    seg = pd.read_csv(RAW_DIR / "segment_speeds_selected.csv")
    seg = seg[seg["route_id"].isin(load_routes()) & (seg["route_type"] != "School")
              & seg["day_of_week"].isin(WEEKDAYS)].copy()
    lengths = seg.groupby(["route_id", "direction"]).apply(route_length).rename("length_miles")

    key = ["route_id", "direction", "year", "month", "day_of_week", "hour_of_day"]
    seg["trip_miles"] = seg["road_distance"] * seg["bus_trip_count"]
    seg["trip_minutes"] = seg["average_travel_time"] * seg["bus_trip_count"]

    cell = seg.groupby(key)[["trip_miles", "trip_minutes"]].sum()
    cell["mph"] = cell["trip_miles"] / (cell["trip_minutes"] / 60)
    cell = cell.join(lengths, on=["route_id", "direction"]).reset_index()
    cell["one_way_min"] = cell["length_miles"] / cell["mph"] * 60
    n_days = cell.apply(lambda r: weekdays_in_month(r["year"], r["month"], r["day_of_week"]), axis=1)
    cell["mta_buses"] = cell["trip_minutes"] / n_days / 60       # trip_minutes covers every such weekday in the month

    n_dirs = seg.groupby("route_id")["direction"].nunique()
    hour_key = ["route_id", "year", "month", "day_of_week", "hour_of_day"]
    hourly = cell.groupby(hour_key).agg(T_min=("one_way_min", "sum"), dirs=("direction", "size"),
                                        mta_buses=("mta_buses", "sum")).reset_index()
    hourly = hourly[hourly["dirs"] == hourly["route_id"].map(n_dirs)]
    hourly["block"] = hourly["hour_of_day"].map(hour_to_block)

    travel = (hourly.groupby(["route_id", "year", "month", "block"])
              .agg(T_min=("T_min", "mean"), mta_buses=("mta_buses", "mean"))
              .reset_index().rename(columns={"route_id": "route"}))
    travel["month"] = pd.PeriodIndex.from_fields(year=travel["year"], month=travel["month"], freq="M").astype(str)
    travel["route_miles"] = travel["route"].map(lengths.groupby("route_id").mean())    # average of both directions
    travel = travel.drop(columns="year")[["route", "month", "block", "T_min", "mta_buses", "route_miles"]].round(2)
    travel["block"] = pd.Categorical(travel["block"], categories=blocks["block"], ordered=True)
    travel = travel.sort_values(["route", "month", "block"]).reset_index(drop=True)
    log.info("Travel times: %d rows (%d routes, %d months)",
             len(travel), travel["route"].nunique(), travel["month"].nunique())
    return travel


def build_slots(travel: pd.DataFrame, blocks: pd.DataFrame) -> pd.DataFrame:
    """One row per gene (route x block), from training months only."""
    train = travel[travel["month"] <= TRAIN_END]
    slots = train.groupby(["route", "block"]).agg(
        T_median=("T_min", "median"),
        T_p10=("T_min", lambda x: x.quantile(0.1)),
        T_p90=("T_min", lambda x: x.quantile(0.9)),
        mta_buses=("mta_buses", "median"),
        route_miles=("route_miles", "first"),
    ).reset_index()
    slots["gene_min"] = slots["mta_buses"].apply(lambda b: max(1, math.floor(GENE_MIN_FACTOR * b)))
    slots["gene_max"] = slots["mta_buses"].apply(lambda b: max(2, math.ceil(GENE_MAX_FACTOR * b)))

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

    travel = clean_travel_times(blocks, hour_to_block)
    travel.to_csv(PROCESSED_DIR / "travel_times_by_block.csv", index=False)

    slots = build_slots(travel, blocks)
    slots.to_csv(PROCESSED_DIR / "slots.csv", index=False)

    log.info("Saved demand_by_block.csv, travel_times_by_block.csv and slots.csv to %s", PROCESSED_DIR)


if __name__ == "__main__":
    main()
