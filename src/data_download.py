"""Download MTA bus ridership data from New York State's open data portal.

Source: "MTA Bus Hourly Ridership: Beginning 2025" (data.ny.gov, dataset gxb3-akrn).
The portal's SoQL API aggregates the data on the server, so we never download
the full ~167 million rows.
"""
import io
import logging
import time
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests

BASE = "https://data.ny.gov/resource/gxb3-akrn.csv?"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
TIMEOUT_SECONDS = 600  # give up after 10 minutes

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def run_query(query: dict) -> pd.DataFrame:
    """Send a SoQL query to the portal and return the result as a DataFrame."""
    url = BASE + urlencode(query)
    log.info("Query URL: %s", url)
    log.info("Waiting for the server to calculate (can take a few minutes)...")
    start = time.time()
    response = requests.get(url, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()  # stops with a clear error if the server refused
    log.info("Response received in %.1f s (%.1f KB)",
             time.time() - start, len(response.content) / 1024)
    return pd.read_csv(io.StringIO(response.text))


def download_route_totals(year: int = 2025) -> pd.DataFrame:
    """Total boardings per route for one calendar year, busiest first.

    Used only to choose which routes to study.
    """
    log.info("Downloading route totals for %d", year)
    query = {
        "$select": "bus_route, sum(ridership) AS total",
        "$where": (
            f"transit_timestamp between '{year}-01-01T00:00:00' "
            f"and '{year}-12-31T23:00:00'"
        ),
        "$group": "bus_route",
        "$order": "total DESC",
        "$limit": 1000,
    }
    routes = run_query(query)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"route_totals_{year}.csv"
    routes.to_csv(out_path, index=False)
    log.info("Saved %d routes to %s", len(routes), out_path)
    return routes


def download_monthly_totals(start: str = "2025-01", end: str | None = None) -> pd.DataFrame:
    """Total boardings per route per month, one month per request.

    Asking month by month keeps each server query small enough not to time out.
    Each month is cached in data/raw/monthly/, so re-runs skip finished months.
    """
    end = end or pd.Timestamp.today().strftime("%Y-%m")
    months = pd.period_range(start, end, freq="M")
    cache_dir = RAW_DIR / "monthly"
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

if __name__ == "__main__":
    totals_path = RAW_DIR / "route_totals_2025.csv"
    if totals_path.exists():
        log.info("Route totals already downloaded, skipping (%s)", totals_path)
    else:
        download_route_totals()

    monthly = download_monthly_totals()
    print(monthly.head(20).to_string(index=False))
