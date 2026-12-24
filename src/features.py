"""Build the feature table for the demand forecast.

Input:  data/processed/demand_by_block.csv   boardings per route, service day and block
Output: data/processed/features.csv          one row per route, service day and block, with
                                             calendar features, past-demand features and
                                             the train / validation / test label

Every past-demand feature looks at least 7 days back, because the GA plans a week
ahead and the latest week is not known yet when the plan is made. Lags are looked up
by date, so a missing day gives a blank value instead of a value from the wrong day.
"""
import logging
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"

TRAIN_END = "2026-04-30"      # last training day
VAL_END = "2026-07-31"        # last validation day; later days are the test set
LAG_DAYS = [7, 14, 21, 28]    # same weekday 1 to 4 weeks earlier

# Holidays grouped by how much ridership drops (see notebooks/02_eda.ipynb):
# major = riders fall to ~30-45% of a normal day; none = NY-only days with normal ridership.
# Every other holiday counts as moderate (~60-90%).
MAJOR_HOLIDAYS = {"New Year's Day", "Thanksgiving Day", "Christmas Day"}
NO_IMPACT_HOLIDAYS = {"Lincoln's Birthday", "Susan B. Anthony Day", "Election Day"}

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def holiday_impact(name: str | None) -> int:
    """0 = none (ordinary day or a no-impact holiday), 1 = moderate, 2 = major."""
    if name is None:
        return 0
    name = name.replace(" (observed)", "")
    if name in MAJOR_HOLIDAYS:
        return 2
    if name in NO_IMPACT_HOLIDAYS:
        return 0
    return 1


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Day of week, month, weekend flag and holiday impact (New York calendar)."""
    date = df["service_date"]
    ny_holidays = holidays.US(state="NY", years=range(date.dt.year.min(), date.dt.year.max() + 1))
    df["day_of_week"] = date.dt.day_of_week                  # 0 = Monday
    df["month"] = date.dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["holiday_impact"] = date.dt.date.map(lambda d: holiday_impact(ny_holidays.get(d)))
    return df


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Boardings in the same route and block 7, 14, 21 and 28 days earlier,
    plus their average and spread (the last 4 weeks)."""
    past = df[["route", "block", "service_date", "boardings"]]
    for k in LAG_DAYS:
        shifted = past.assign(service_date=past["service_date"] + pd.Timedelta(days=k))
        df = df.merge(shifted.rename(columns={"boardings": f"lag_{k}"}),
                      on=["route", "block", "service_date"], how="left")
    lag_cols = [f"lag_{k}" for k in LAG_DAYS]
    df["mean_4w"] = df[lag_cols].mean(axis=1)                # skips blanks
    df["std_4w"] = df[lag_cols].std(axis=1)
    return df.drop(columns="lag_21")                         # used only inside the 4-week stats


def add_split(df: pd.DataFrame) -> pd.DataFrame:
    """Chronological train / validation / test label."""
    df["split"] = np.select(
        [df["service_date"] <= TRAIN_END, df["service_date"] <= VAL_END],
        ["train", "val"], default="test")
    return df


if __name__ == "__main__":
    demand = pd.read_csv(PROCESSED_DIR / "demand_by_block.csv", parse_dates=["service_date"])
    features = add_split(add_lags(add_calendar(demand)))
    block_order = pd.read_csv(PROCESSED_DIR / "time_blocks.csv")["block"]
    features["block"] = pd.Categorical(features["block"], categories=block_order, ordered=True)
    features = features.sort_values(["route", "service_date", "block"]).reset_index(drop=True)

    out_path = PROCESSED_DIR / "features.csv"
    features.round({"mean_4w": 1, "std_4w": 1}).to_csv(out_path, index=False)
    log.info("Saved %d rows to %s", len(features), out_path)

    usable = features.dropna(subset=["boardings", "lag_28"])
    summary = usable.groupby("split", sort=False).agg(days=("service_date", "nunique"), rows=("route", "size"))
    log.info("Rows with a target and all lags, by split:\n%s", summary.to_string())
    impact_days = features.groupby("holiday_impact")["service_date"].nunique()
    log.info("Days by holiday impact (0 none, 1 moderate, 2 major): %s", impact_days.to_dict())
    print(features[features["route"] == "B6"].iloc[200:206].to_string(index=False))
