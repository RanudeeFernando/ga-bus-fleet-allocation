"""
Downloads the MTA bus data from New York State's open data portal (data.ny.gov).

Datasets:
- MTA Bus Hourly Ridership (gxb3-akrn)
- MTA Bus Route Segment Speeds (kufs-yh3x)

The portal filters and sums the rows before sending them, so the full dataset is never downloaded.
Each month is saved as a separate file, so later runs only download missing months.
"""
import io
import logging
import time
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests

RIDERSHIP_URL = "https://data.ny.gov/resource/gxb3-akrn.csv?"
TRAVEL_TIMES_URL = "https://data.ny.gov/resource/kufs-yh3x.csv?"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DIR = RAW_DIR.parent / "processed"

# Maximum waiting time for a response
TIMEOUT_SECONDS = 600

# Study period
FIRST_MONTH = "2025-01"
LAST_MONTH = "2026-11"

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def run_query(query: dict, url: str = RIDERSHIP_URL) -> pd.DataFrame:
    """Send a query to the portal and return the result as a table."""
    full_url = url + urlencode(query)
    log.info("Query URL: %s", full_url)
    log.info("Waiting for the server response...")
    start = time.time()
    try:
        response = requests.get(full_url, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
    except requests.RequestException as error:
        log.error("Download failed (%s). Check the internet connection and run main.py again.", type(error).__name__)
        raise SystemExit(1)
    log.info("Response received in %.1f s (%.1f KB)",
             time.time() - start, len(response.content) / 1024)
    return pd.read_csv(io.StringIO(response.text))


def download_monthly_ridership() -> pd.DataFrame:
    """Download the monthly ridership of every route."""
    cache_dir = RAW_DIR / "monthly_route_totals"
    cache_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for month in pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M"):
        path = cache_dir / f"{month}.csv"
        if path.exists():
            log.info("%s already downloaded, skipping", month)
            frames.append(pd.read_csv(path))
            continue
        first = month.start_time.strftime("%Y-%m-%dT%H:%M:%S")
        after = (month + 1).start_time.strftime("%Y-%m-%dT%H:%M:%S")
        query = {
            "$select": "bus_route, sum(ridership) AS total",
            "$where": f"transit_timestamp >= '{first}' and transit_timestamp < '{after}'",
            "$group": "bus_route",
            "$limit": 1000,
        }
        log.info("Month %s", month)
        df = run_query(query)
        if df.empty:
            log.info("No data for %s, stopping here", month)
            break
        df.insert(1, "month", str(month))
        df.to_csv(path, index=False)
        frames.append(df)

    monthly = pd.concat(frames, ignore_index=True)
    out_path = RAW_DIR / "monthly_totals_by_route.csv"
    monthly.to_csv(out_path, index=False)
    log.info("Saved %d rows (%d routes, %d months) to %s",
             len(monthly), monthly["bus_route"].nunique(),
             monthly["month"].nunique(), out_path)
    return monthly


def download_route_types() -> pd.DataFrame:
    """Download the monthly trips of every route by service type, such as Local or Limited."""
    cache_dir = RAW_DIR / "route_types_by_month"
    cache_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for month in pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M"):
        path = cache_dir / f"{month}.csv"
        if path.exists():
            log.info("%s already downloaded, skipping", month)
            frames.append(pd.read_csv(path))
            continue
        query = {
            "$select": "route_id, route_type, sum(bus_trip_count) AS trips",
            "$where": f"year = {month.year} and month = {month.month}",
            "$group": "route_id, route_type",
            "$limit": 5000,
        }
        log.info("Month %s", month)
        df = run_query(query, url=TRAVEL_TIMES_URL)
        if df.empty:
            log.info("No data for %s, stopping here", month)
            break
        df.insert(0, "month", str(month))
        df.to_csv(path, index=False)
        frames.append(df)

    route_types = pd.concat(frames, ignore_index=True)
    out_path = RAW_DIR / "route_types.csv"
    route_types.to_csv(out_path, index=False)
    log.info("Saved trip types of %d routes, %d months to %s",
             route_types["route_id"].nunique(), route_types["month"].nunique(), out_path)
    return route_types


def download_hourly_ridership() -> pd.DataFrame:
    """Download the hourly ridership of the selected routes."""
    routes = pd.read_csv(PROCESSED_DIR / "selected_routes.csv")["route"].tolist()
    # Format the routes for the query: 'B1', 'B82', ...
    route_list = ", ".join(f"'{r}'" for r in routes)
    cache_dir = RAW_DIR / "hourly_ridership_by_month"
    cache_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for month in pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M"):
        path = cache_dir / f"{month}.csv"
        if path.exists():
            log.info("%s already downloaded, skipping", month)
            frames.append(pd.read_csv(path))
            continue
        first = month.start_time.strftime("%Y-%m-%dT%H:%M:%S")
        after = (month + 1).start_time.strftime("%Y-%m-%dT%H:%M:%S")
        query = {
            "$select": "transit_timestamp, bus_route, sum(ridership) AS ridership",
            "$where": (
                f"bus_route in ({route_list}) and "
                f"transit_timestamp >= '{first}' and transit_timestamp < '{after}'"
            ),
            "$group": "transit_timestamp, bus_route",
            "$order": "transit_timestamp, bus_route",
            "$limit": 50000,
        }
        log.info("Month %s", month)
        df = run_query(query)
        df.to_csv(path, index=False)
        log.info("%s: %d rows", month, len(df))
        frames.append(df)

    hourly = pd.concat(frames, ignore_index=True)
    out_path = RAW_DIR / "hourly_ridership_selected.csv"
    hourly.to_csv(out_path, index=False)
    log.info("Saved %d rows (%d routes) to %s",
             len(hourly), hourly["bus_route"].nunique(), out_path)
    return hourly


def download_travel_times() -> pd.DataFrame:
    """Download the travel times between stops for the selected routes."""
    routes = pd.read_csv(PROCESSED_DIR / "selected_routes.csv")["route"].tolist()
    # Format the routes for the query: 'B1', 'B82', ...
    route_list = ", ".join(f"'{r}'" for r in routes)
    cache_dir = RAW_DIR / "segment_speeds_by_month"
    cache_dir.mkdir(parents=True, exist_ok=True)
    columns = ("year, month, day_of_week, hour_of_day, route_id, direction, route_type, "
               "stop_order, timepoint_stop_id, next_timepoint_stop_id, "
               "road_distance, average_travel_time, bus_trip_count")

    frames = []
    for month in pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M"):
        path = cache_dir / f"{month}.csv"
        if path.exists():
            log.info("%s already downloaded, skipping", month)
            frames.append(pd.read_csv(path))
            continue
        query = {
            "$select": columns,
            "$where": f"route_id in ({route_list}) and year = {month.year} and month = {month.month}",
            "$order": "route_id, direction, day_of_week, hour_of_day, stop_order",
            "$limit": 200000,
        }
        log.info("Month %s", month)
        df = run_query(query, url=TRAVEL_TIMES_URL)
        if df.empty:
            log.info("No data for %s, stopping here", month)
            break
        df.to_csv(path, index=False)
        log.info("%s: %d rows", month, len(df))
        frames.append(df)

    segments = pd.concat(frames, ignore_index=True)
    out_path = RAW_DIR / "segment_speeds_selected.csv"
    segments.to_csv(out_path, index=False)
    log.info("Saved %d rows (%d routes, %d months) to %s",
             len(segments), segments["route_id"].nunique(),
             segments[["year", "month"]].drop_duplicates().shape[0], out_path)
    return segments
