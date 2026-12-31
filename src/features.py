"""
Builds the input features for the ridership forecast.

Input:
- demand_by_block.csv: riders per route, day and block

Output:
- features.csv: the same rows with calendar features, past ridership and the data split

Past ridership is always at least 7 days old, because the plan is made one week ahead.
"""
import logging
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"

# Last day of the training and validation data, with later days used for testing
TRAIN_END = "2026-04-30"
VAL_END = "2026-07-31"

# Same weekday 1 to 4 weeks earlier
LAG_DAYS = [7, 14, 21, 28]

# Holiday groups from 02_eda.ipynb, with all other holidays counted as moderate
MAJOR_HOLIDAYS = {"New Year's Day", "Thanksgiving Day", "Christmas Day"}
NO_IMPACT_HOLIDAYS = {"Lincoln's Birthday", "Susan B. Anthony Day", "Election Day"}

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def holiday_impact(name: str | None) -> int:
    """Return the holiday impact: 0 for none, 1 for moderate and 2 for major."""
    if name is None:
        return 0
    name = name.replace(" (observed)", "")
    if name in MAJOR_HOLIDAYS:
        return 2
    if name in NO_IMPACT_HOLIDAYS:
        return 0
    return 1


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Add the day of the week, month, weekend flag and holiday impact."""
    date = df["service_date"]
    ny_holidays = holidays.US(state="NY", years=range(date.dt.year.min(), date.dt.year.max() + 1))
    # Day of the week, where 0 is Monday
    df["day_of_week"] = date.dt.day_of_week
    df["month"] = date.dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["holiday_impact"] = date.dt.date.map(lambda d: holiday_impact(ny_holidays.get(d)))
    return df


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Add the riders 1 to 4 weeks earlier, with their average and spread."""
    # Match by date, so a missing day stays blank
    past = df[["route", "block", "service_date", "boardings"]]
    for k in LAG_DAYS:
        shifted = past.assign(service_date=past["service_date"] + pd.Timedelta(days=k))
        df = df.merge(shifted.rename(columns={"boardings": f"lag_{k}"}),
                      on=["route", "block", "service_date"], how="left")
    lag_cols = [f"lag_{k}" for k in LAG_DAYS]

    # Average and spread of the last 4 weeks, ignoring blanks
    df["mean_4w"] = df[lag_cols].mean(axis=1)
    df["std_4w"] = df[lag_cols].std(axis=1)

    # Week 3 is only needed for the average and spread
    return df.drop(columns="lag_21")


def add_split(df: pd.DataFrame) -> pd.DataFrame:
    """Label each row as training, validation or test data by date."""
    df["split"] = np.select(
        [df["service_date"] <= TRAIN_END, df["service_date"] <= VAL_END],
        ["train", "val"], default="test")
    return df


def main() -> None:
    demand = pd.read_csv(PROCESSED_DIR / "demand_by_block.csv", parse_dates=["service_date"])
    features = add_split(add_lags(add_calendar(demand)))
    block_order = pd.read_csv(PROCESSED_DIR / "time_blocks.csv")["block"]
    features["block"] = pd.Categorical(features["block"], categories=block_order, ordered=True)
    features = features.sort_values(["route", "service_date", "block"]).reset_index(drop=True)

    out_path = PROCESSED_DIR / "features.csv"
    features.round({"mean_4w": 1, "std_4w": 1}).to_csv(out_path, index=False)
    log.info("Saved %d rows to %s", len(features), out_path)

    # Summary of the rows in each split
    usable = features.dropna(subset=["boardings", "lag_28"])
    summary = usable.groupby("split", sort=False).agg(days=("service_date", "nunique"), rows=("route", "size"))
    log.info("Rows with a target and all lags, by split:\n%s", summary.to_string())
    impact_days = features.groupby("holiday_impact")["service_date"].nunique()
    log.info("Days by holiday impact (0 none, 1 moderate, 2 major): %s", impact_days.to_dict())
