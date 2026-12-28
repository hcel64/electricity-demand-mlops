"""Error metric, backtest and the choice of the model to publish."""

import pandas as pd

from demand import config


def wmape(actual: pd.Series, forecast: pd.Series) -> float:
    """Sum of absolute errors divided by the sum of actual values."""
    if not actual.index.equals(forecast.index):
        raise ValueError("Actual and forecast dates do not match")
    return float((actual - forecast).abs().sum() / actual.abs().sum())


def backtest(models: list, daily: pd.Series) -> pd.DataFrame:
    """Repeat the weekly job on the last TEST_WEEKS weeks.

    Each model is fitted once, on data from before the first test week. It then
    forecasts week by week and sees only the days before each forecast.
    """
    first = len(daily) - config.TEST_WEEKS * config.HORIZON
    rows = []
    for model in models:
        model.fit(daily.iloc[:first])
        for week in range(config.TEST_WEEKS):
            origin = first + week * config.HORIZON
            forecast = model.forecast(daily.iloc[:origin])
            actual = daily.iloc[origin : origin + config.HORIZON]
            if not actual.index.equals(forecast.index):
                raise ValueError(f"{model.name} returned the wrong dates")
            rows.append(
                pd.DataFrame(
                    {"model": model.name, "week": week + 1, "actual_gw": actual, "forecast_gw": forecast}
                ).rename_axis("date")
            )
    return pd.concat(rows).reset_index()


def score(results: pd.DataFrame) -> dict[str, float]:
    """WMAPE of each model over the whole backtest."""
    return {name: wmape(group["actual_gw"], group["forecast_gw"]) for name, group in results.groupby("model")}


def choose(scores: dict[str, float]) -> str | None:
    """The better of the two models, or None when neither beats the baseline."""
    candidates = {name: value for name, value in scores.items() if name != "naive"}
    best = min(candidates, key=candidates.get)
    return best if candidates[best] < scores["naive"] else None
