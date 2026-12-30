"""Download MTA bus data from New York State's open data portal (data.ny.gov).

Sources:
    MTA Bus Hourly Ridership: Beginning 2025   dataset gxb3-akrn
    MTA Bus Route Segment Speeds               dataset kufs-yh3x
The portal's SoQL API aggregates the data on the server, so we never download
the full ~167 million ridership rows.
"""
import io
import logging
import time
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests

BASE = "https://data.ny.gov/resource/gxb3-akrn.csv?"
SEGMENTS_BASE = "https://data.ny.gov/resource/kufs-yh3x.csv?"  # MTA Bus Route Segment Speeds
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DIR = RAW_DIR.parent / "processed"
TIMEOUT_SECONDS = 600  # give up after 10 minutes
LAST_MONTH = "2026-11"  # last month of data used in the project

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def run_query(query: dict, base: str = BASE) -> pd.DataFrame:
    """Send a SoQL query to the portal and return the result as a DataFrame."""
    url = base + urlencode(query)
    log.info("Query URL: %s", url)
    log.info("Waiting for the server response...")
    start = time.time()
    try:
        response = requests.get(url, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()  # error if the server refused
    except requests.RequestException as error:
        log.error("Download failed (%s). Check the internet connection and run main.py again.", type(error).__name__)
        raise SystemExit(1)
    log.info("Response received in %.1f s (%.1f KB)",
             time.time() - start, len(response.content) / 1024)
    return pd.read_csv(io.StringIO(response.text))


def download_monthly_totals(start: str = "2025-01", end: str | None = None) -> pd.DataFrame:
    """Total boardings per route per month, one month per request.

    Asking month by month keeps each server query small enough not to time out.
    Each month is cached in data/raw/monthly_route_totals/, so re-runs skip finished months.
    """
    end = end or LAST_MONTH
    months = pd.period_range(start, end, freq="M")
    cache_dir = RAW_DIR / "monthly_route_totals"
    cache_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for m in months:
        path = cache_dir / f"{m}.csv"
        if path.exists():
            log.info("%s already downloaded, skipping", m)
            frames.append(pd.read_csv(path))
            continue
        first = m.start_time.strftime("%Y-%m-%dT%H:%M:%S")
        after = (m + 1).start_time.strftime("%Y-%m-%dT%H:%M:%S")
        query = {
            "$select": "bus_route, sum(ridership) AS total",
            "$where": f"transit_timestamp >= '{first}' and transit_timestamp < '{after}'",
            "$group": "bus_route",
            "$limit": 1000,
        }
        log.info("Month %s", m)
        df = run_query(query)
        if df.empty:
            log.info("No data for %s, stopping here (latest month reached)", m)
            break
        df.insert(1, "month", str(m))
        df.to_csv(path, index=False)
        frames.append(df)

    monthly = pd.concat(frames, ignore_index=True)
    out_path = RAW_DIR / "monthly_totals_by_route.csv"
    monthly.to_csv(out_path, index=False)
    log.info("Saved %d rows (%d routes, %d months) to %s",
             len(monthly), monthly["bus_route"].nunique(),
             monthly["month"].nunique(), out_path)
    return monthly


def download_route_types(start: str = "2025-01", end: str | None = None) -> pd.DataFrame:
    """Bus trips per route, trip type (Local, Limited, ...) and month, for all routes.

    Comes from the segment speeds dataset, so it also shows which routes have travel times
    in which months. Downloads month by month, caching each month in data/raw/route_types_by_month/.
    """
    end = end or LAST_MONTH
    cache_dir = RAW_DIR / "route_types_by_month"
    cache_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for m in pd.period_range(start, end, freq="M"):
        path = cache_dir / f"{m}.csv"
        if path.exists():
            log.info("%s already downloaded, skipping", m)
            frames.append(pd.read_csv(path))
            continue
        query = {
            "$select": "route_id, route_type, sum(bus_trip_count) AS trips",
            "$where": f"year = {m.year} and month = {m.month}",
            "$group": "route_id, route_type",
            "$limit": 5000,
        }
        log.info("Month %s", m)
        df = run_query(query, base=SEGMENTS_BASE)
        if df.empty:
            log.info("No segment data for %s yet, stopping here", m)
            break
        df.insert(0, "month", str(m))
        df.to_csv(path, index=False)
        frames.append(df)

    route_types = pd.concat(frames, ignore_index=True)
    out_path = RAW_DIR / "route_types.csv"
    route_types.to_csv(out_path, index=False)
    log.info("Saved trip types of %d routes, %d months to %s",
             route_types["route_id"].nunique(), route_types["month"].nunique(), out_path)
    return route_types


def download_hourly_ridership(start: str = "2025-01", end: str | None = None) -> pd.DataFrame:
    """Hourly boardings per route for the routes in data/processed/selected_routes.csv.

    Sums over payment methods and fare classes. Downloads month by month,
    caching each month in data/raw/hourly_ridership_by_month/. Skips the current, unfinished month.
    """
    routes = pd.read_csv(PROCESSED_DIR / "selected_routes.csv")["route"].tolist()
    route_list = ", ".join(f"'{r}'" for r in routes)  # 'B1', 'B82', ...
    end = end or LAST_MONTH
    cache_dir = RAW_DIR / "hourly_ridership_by_month"
    cache_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for m in pd.period_range(start, end, freq="M"):
        path = cache_dir / f"{m}.csv"
        if path.exists():
            log.info("%s already downloaded, skipping", m)
            frames.append(pd.read_csv(path))
            continue
        first = m.start_time.strftime("%Y-%m-%dT%H:%M:%S")
        after = (m + 1).start_time.strftime("%Y-%m-%dT%H:%M:%S")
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
        log.info("Month %s", m)
        df = run_query(query)
        df.to_csv(path, index=False)
        log.info("%s: %d rows", m, len(df))
        frames.append(df)

    hourly = pd.concat(frames, ignore_index=True)
    out_path = RAW_DIR / "hourly_ridership_selected.csv"
    hourly.to_csv(out_path, index=False)
    log.info("Saved %d rows (%d routes) to %s",
             len(hourly), hourly["bus_route"].nunique(), out_path)
    return hourly


def download_segment_speeds(start: str = "2025-01", end: str | None = None) -> pd.DataFrame:
    """Average travel time per timepoint segment for the selected routes.

    One row per route, direction, segment, month, day of week and hour.
    Summing the segments gives the round-trip time T used in the GA.
    Downloads month by month, caching each month in data/raw/segment_speeds_by_month/.
    """
    routes = pd.read_csv(PROCESSED_DIR / "selected_routes.csv")["route"].tolist()
    route_list = ", ".join(f"'{r}'" for r in routes)
    end = end or LAST_MONTH
    cache_dir = RAW_DIR / "segment_speeds_by_month"
    cache_dir.mkdir(parents=True, exist_ok=True)
    columns = ("year, month, day_of_week, hour_of_day, route_id, direction, route_type, "
               "stop_order, timepoint_stop_id, next_timepoint_stop_id, "
               "road_distance, average_travel_time, bus_trip_count")

    frames = []
    for m in pd.period_range(start, end, freq="M"):
        path = cache_dir / f"{m}.csv"
        if path.exists():
            log.info("%s already downloaded, skipping", m)
            frames.append(pd.read_csv(path))
            continue
        query = {
            "$select": columns,
            "$where": f"route_id in ({route_list}) and year = {m.year} and month = {m.month}",
            "$order": "route_id, direction, day_of_week, hour_of_day, stop_order",
            "$limit": 200000,
        }
        log.info("Month %s", m)
        df = run_query(query, base=SEGMENTS_BASE)
        if df.empty:
            log.info("No segment data for %s yet, stopping here", m)
            break
        df.to_csv(path, index=False)
        log.info("%s: %d rows", m, len(df))
        frames.append(df)

    segments = pd.concat(frames, ignore_index=True)
    out_path = RAW_DIR / "segment_speeds_selected.csv"
    segments.to_csv(out_path, index=False)
    log.info("Saved %d rows (%d routes, %d months) to %s",
             len(segments), segments["route_id"].nunique(),
             segments[["year", "month"]].drop_duplicates().shape[0], out_path)
    return segments


def main() -> None:
    # Monthly totals for all routes, used by notebooks/01_route_selection.ipynb
    monthly_path = RAW_DIR / "monthly_totals_by_route.csv"
    if monthly_path.exists():
        log.info("Monthly totals already downloaded, skipping (%s)", monthly_path)
    else:
        download_monthly_totals()

    # Trip types for all routes, also used by notebook 01
    if (RAW_DIR / "route_types.csv").exists():
        log.info("Trip types already downloaded, skipping")
    else:
        download_route_types()

    # Hourly ridership and segment speeds need the route list from notebook 01
    if not (PROCESSED_DIR / "selected_routes.csv").exists():
        log.info("No selected_routes.csv yet: run notebooks/01_route_selection.ipynb, "
                 "then run this script again")
    else:
        download_hourly_ridership()
        download_segment_speeds()


if __name__ == "__main__":
    main()
