from datetime import date

import pandas as pd
import pytest

from demand import config, evaluate, models, monitor, pipeline


@pytest.fixture
def saved(daily, small):
    path = small / "daily.csv"
    daily.to_csv(path)
    return path


def test_two_weekly_runs(saved, small):
    first, second = date(2026, 12, 14), date(2026, 12, 21)
    codes = [pipeline.run(first, saved), pipeline.run(second, saved), pipeline.run(second, saved)]
    assert set(codes) <= {0, 2}

    forecasts = pd.read_csv(config.RESULTS / "forecasts.csv")
    runs = pd.read_csv(config.RESULTS / "runs.csv")
    assert not forecasts.duplicated(["run_date", "model", "date"]).any()  # the rerun added nothing
    assert len(forecasts) == 2 * 3 * 7
    assert list(runs["run_date"]) == ["2026-12-14", "2026-12-21"]
    # The first week is over at the second run, the second week is not.
    assert forecasts.groupby("run_date")["actual_gw"].count().to_dict() == {"2026-12-14": 21, "2026-12-21": 0}
    assert (config.ARTIFACTS / "arima.pkl").exists() and (config.ARTIFACTS / "tft.pt").exists()


def test_nothing_is_published_when_the_baseline_wins(saved, small, monkeypatch):
    monkeypatch.setattr(evaluate, "choose", lambda scores: None)
    assert pipeline.run(date(2026, 12, 28), saved) == 2
    assert not pd.read_csv(config.RESULTS / "forecasts.csv")["published"].any()
    assert not (config.RESULTS / "latest_forecast.png").exists()


def test_impossible_forecast_is_not_saved(saved, small, monkeypatch):
    monkeypatch.setattr(models.SeasonalNaive, "forecast", lambda self, h: pd.Series(500.0, models.future_dates(h)))
    with pytest.raises(ValueError, match="impossible"):
        pipeline.run(date(2026, 12, 28), saved)
    assert not (config.RESULTS / "forecasts.csv").exists()


def test_alerts():
    realised = pd.DataFrame(
        [["2026-12-14", "arima", True, 0.09]], columns=["run_date", "model", "published", "realised_wmape"]
    )
    runs = pd.DataFrame({"run_date": ["2026-12-14"], "wmape_arima": [0.03]})
    assert len(monitor.find_alerts(realised, runs, change=0.0)) == 1
    assert len(monitor.find_alerts(realised, runs, change=-0.2)) == 2
    assert monitor.find_alerts(realised.assign(realised_wmape=0.04), runs, change=0.05) == []
