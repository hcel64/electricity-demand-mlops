from datetime import date

import numpy as np
import pandas as pd
import pytest

from demand import data

TODAY = date(2026, 12, 28)


def test_good_data_passes(daily):
    clean, filled = data.validate(daily, TODAY)
    assert filled == 0
    pd.testing.assert_series_equal(clean, daily)


def test_small_gap_uses_the_same_day_a_week_earlier(daily):
    daily.iloc[500] = np.nan
    clean, filled = data.validate(daily, TODAY)
    assert filled == 1
    assert clean.iloc[500] == daily.iloc[493]


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda s: s.mask(s.index.isin(s.index[100:110])), "missing"),
        (lambda s: s.where(s.index != s.index[50], -5.0), "outside"),
        (lambda s: s.where(s.index != s.index[50], 55000.0), "outside"),
        (lambda s: s.iloc[:-5], "stale"),
        (lambda s: s.iloc[-300:], "history"),
        (lambda s: pd.concat([s, s.iloc[-1:]]), "duplicated"),
    ],
)
def test_bad_data_stops_the_run(daily, damage, message):
    with pytest.raises(data.DataError, match=message):
        data.validate(damage(daily), TODAY)


def test_incomplete_last_day_is_dropped():
    index = pd.date_range("2026-06-01", "2026-06-03 12:00", freq="15min", tz="Europe/Berlin")
    daily = data.to_daily(pd.Series(50000.0, index=index.tz_convert("UTC")))
    assert list(daily.index) == list(pd.date_range("2026-06-01", periods=2))
    assert (daily == 50.0).all()


def test_clock_change_days_count_as_complete():
    for day in ("2026-03-29", "2026-10-25"):  # 23 and 25 hours long
        start = pd.Timestamp(day, tz="Europe/Berlin")
        index = pd.date_range(start, start + pd.DateOffset(days=1), freq="15min", inclusive="left")
        assert len(data.to_daily(pd.Series(50000.0, index=index.tz_convert("UTC")))) == 1


class Answer:
    def __init__(self, status, payload=None, headers=None):
        self.status_code, self.payload, self.headers = status, payload, headers or {}

    def json(self):
        return self.payload


def test_download_waits_when_the_api_is_busy(monkeypatch):
    good = {"unix_seconds": [0], "production_types": [{"name": "Load", "data": [1.0]}]}
    answers = iter([Answer(429, headers={"Retry-After": "7"}), Answer(503), Answer(200, good)])
    waits = []
    monkeypatch.setattr(data.requests, "get", lambda *a, **k: next(answers))
    monkeypatch.setattr(data.time, "sleep", waits.append)
    assert len(data.fetch_chunk(TODAY, TODAY)) == 1
    assert waits == [8, 30]


def test_download_gives_up_with_a_clear_message(monkeypatch):
    monkeypatch.setattr(data.requests, "get", lambda *a, **k: Answer(500))
    monkeypatch.setattr(data.time, "sleep", lambda seconds: None)
    with pytest.raises(data.DataError, match="HTTP 500"):
        data.fetch_chunk(TODAY, TODAY)
