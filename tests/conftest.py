import numpy as np
import pandas as pd
import pytest

from demand import config


@pytest.fixture
def daily():
    """Three years of made-up demand with a weekly pattern. No test needs the internet."""
    rng = np.random.default_rng(0)
    dates = pd.date_range(end="2026-12-27", periods=config.HISTORY_DAYS, name="date")
    values = 55 - 8 * (dates.dayofweek >= 5) + rng.normal(0, 1, len(dates))
    return pd.Series(values, index=dates, name="load_gw")


@pytest.fixture
def small(monkeypatch, tmp_path):
    """Short training and temporary folders, so tests are quick and touch no real results."""
    monkeypatch.setattr(config, "MAX_EPOCHS", 2)
    monkeypatch.setattr(config, "TEST_WEEKS", 2)
    monkeypatch.setattr(config, "ARIMA_ORDERS", config.ARIMA_ORDERS[:1])
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "ARTIFACTS", tmp_path / "artifacts")
    return tmp_path
