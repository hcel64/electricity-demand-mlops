import numpy as np
import pandas as pd
import pytest

from demand import config, evaluate, models


@pytest.mark.parametrize("model", [models.SeasonalNaive(), models.Arima(), models.Tft(epochs=1)])
def test_forecast_is_seven_future_days_and_cannot_see_the_future(daily, small, model):
    cut = len(daily) - 14
    model.fit(daily.iloc[:cut])
    forecast = model.forecast(daily.iloc[:cut])
    assert list(forecast.index) == list(daily.index[cut : cut + config.HORIZON])
    assert np.isfinite(forecast).all()
    # Change all later demand: the forecast must stay the same.
    changed = daily.copy()
    changed.iloc[cut:] = 99.0
    pd.testing.assert_series_equal(model.forecast(changed.iloc[:cut]), forecast)


def test_tft_gives_the_same_result_with_the_same_seed(daily, small):
    first, second = (models.Tft(epochs=1).fit(daily).forecast(daily) for _ in range(2))
    pd.testing.assert_series_equal(first, second)


def test_wmape_by_hand():
    days = pd.date_range("2026-01-01", periods=2)
    assert evaluate.wmape(pd.Series([100, 300], days), pd.Series([110, 270], days)) == pytest.approx(0.1)


def test_backtest_only_shows_the_past(daily, small):
    seen = []

    class Spy(models.SeasonalNaive):
        def fit(self, history):
            seen.append(("fit", history.index[-1]))
            return super().fit(history)

        def forecast(self, history):
            seen.append(("forecast", history.index[-1]))
            return super().forecast(history)

    results = evaluate.backtest([Spy()], daily)
    test_days = pd.to_datetime(results["date"])
    assert len(results) == config.TEST_WEEKS * 7
    assert seen[0] == ("fit", test_days.iloc[0] - pd.Timedelta(days=1))
    assert [day for _, day in seen[1:]] == [test_days.iloc[7 * w] - pd.Timedelta(days=1) for w in range(2)]


@pytest.mark.parametrize(
    ("scores", "winner"),
    [
        ({"naive": 0.05, "arima": 0.03, "tft": 0.04}, "arima"),
        ({"naive": 0.05, "arima": 0.06, "tft": 0.04}, "tft"),
        ({"naive": 0.03, "arima": 0.06, "tft": 0.04}, None),
    ],
)
def test_gate(scores, winner):
    assert evaluate.choose(scores) == winner
