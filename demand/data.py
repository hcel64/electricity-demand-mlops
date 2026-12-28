"""Download the load data, turn it into daily averages and check it."""

import time
from datetime import date, timedelta

import pandas as pd
import requests

from demand import config


class DataError(Exception):
    """The data is not good enough to train on."""


def fetch_chunk(start: date, end: date, tries: int = 4) -> pd.Series:
    """Return the load in MW for one period, at the resolution the API gives."""
    params = {"country": config.COUNTRY, "start": start.isoformat(), "end": end.isoformat()}
    problem = "no attempt made"
    for attempt in range(tries):
        wait = 15 * (attempt + 1)
        try:
            response = requests.get(config.API_URL, params=params, timeout=300)
            if response.status_code == 200:
                return parse_load(response.json())
            problem = f"HTTP {response.status_code}"
            if response.status_code == 429:  # too many requests: the API says how long to wait
                wait = int(response.headers.get("Retry-After", 60)) + 1
            elif response.status_code < 500:
                break  # our request is wrong, trying again will not help
        except requests.RequestException as error:
            problem = type(error).__name__
        if attempt < tries - 1:
            time.sleep(wait)
    raise DataError(f"Download failed for {start} to {end}: {problem}")


def parse_load(payload: dict) -> pd.Series:
    """Pick the load series out of the API answer."""
    for item in payload.get("production_types", []):
        if item["name"] == "Load":
            index = pd.to_datetime(payload["unix_seconds"], unit="s", utc=True)
            return pd.Series(item["data"], index=index, dtype=float)
    raise DataError("The API answer has no 'Load' series")


def to_daily(load_mw: pd.Series) -> pd.Series:
    """Average each local calendar day in GW. Incomplete days become missing."""
    local = load_mw[~load_mw.index.duplicated(keep="last")].dropna().tz_convert(config.TIMEZONE)
    if local.empty:
        raise DataError("The API returned no load values")
    days = local.groupby(local.index.tz_localize(None).normalize())
    daily = days.mean().where(days.count() >= config.MIN_POINTS_PER_DAY) / 1000
    daily = daily.asfreq("D")
    daily.index.name, daily.name = "date", "load_gw"
    return daily.loc[: daily.last_valid_index()]


def download(today: date) -> pd.Series:
    """Download three years of daily demand, ending yesterday."""
    end = today - timedelta(days=1)
    start = end - timedelta(days=config.HISTORY_DAYS - 1)
    parts = []
    while start <= end:
        stop = min(start + timedelta(days=364), end)
        parts.append(fetch_chunk(start, stop))
        start = stop + timedelta(days=1)
    return to_daily(pd.concat(parts))


def validate(daily: pd.Series, today: date) -> tuple[pd.Series, int]:
    """Stop on bad data. Return the clean series and the number of days filled in."""
    if daily.index.has_duplicates or not daily.index.is_monotonic_increasing:
        raise DataError("Dates are duplicated or out of order")
    if len(daily) < config.HISTORY_DAYS * 0.95:
        raise DataError(f"Only {len(daily)} days of history")
    age = (pd.Timestamp(today) - daily.index[-1]).days
    if age < 1:
        raise DataError("The series contains today or future dates")
    if age > config.MAX_DATA_AGE_DAYS:
        raise DataError(f"Data is stale: the last complete day is {daily.index[-1].date()}")
    missing = int(daily.isna().sum())
    if missing > config.MAX_MISSING_DAYS:
        raise DataError(f"{missing} days are missing")
    outside = daily[(daily < config.MIN_GW) | (daily > config.MAX_GW)]
    if len(outside):
        raise DataError(f"Values outside {config.MIN_GW}-{config.MAX_GW} GW on {outside.index[0].date()}")
    clean = daily.fillna(daily.shift(config.SEASON))  # a few gaps: use the same day a week earlier
    if clean.isna().any():
        raise DataError("A gap could not be filled")
    return clean, missing
