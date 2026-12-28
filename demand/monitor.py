"""Keep the forecasts, compare them with what really happened, raise alerts."""

from pathlib import Path

import pandas as pd

from demand import config

FORECAST_COLUMNS = ["run_date", "model", "date", "forecast_gw", "published", "actual_gw"]


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def save_run(path: Path, new: pd.DataFrame) -> None:
    """Append rows. Rows of the same run date are replaced, so a rerun adds no duplicates."""
    old = read(path)
    if len(old):
        new = pd.concat([old[~old["run_date"].isin(new["run_date"])], new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    new.to_csv(temporary, index=False)
    temporary.replace(path)  # a crash cannot leave a half-written file


def fill_actuals(forecasts: pd.DataFrame, daily: pd.Series) -> pd.DataFrame:
    """Add the real demand to past forecasts that do not have it yet."""
    if forecasts.empty:
        return forecasts
    known = pd.to_datetime(forecasts["date"]).map(daily)
    return forecasts.assign(actual_gw=forecasts["actual_gw"].astype(float).fillna(known).round(3))


def realised_errors(forecasts: pd.DataFrame) -> pd.DataFrame:
    """WMAPE of each past run and model, only for weeks that are over."""
    columns = ["run_date", "model", "published", "realised_wmape"]
    rows = []
    if len(forecasts):
        for (run_date, model), group in forecasts.groupby(["run_date", "model"]):
            if group["actual_gw"].notna().all():
                error = (group["actual_gw"] - group["forecast_gw"]).abs().sum() / group["actual_gw"].sum()
                rows.append([run_date, model, bool(group["published"].iloc[0]), round(float(error), 4)])
    return pd.DataFrame(rows, columns=columns)


def level_change(daily: pd.Series) -> float:
    """Mean demand of the last 28 days against the same weekdays one year earlier."""
    return float(daily.iloc[-28:].mean() / daily.iloc[-28 - 364 : -364].mean() - 1)


def find_alerts(realised: pd.DataFrame, runs: pd.DataFrame, change: float) -> list[str]:
    """Warnings for a person to look at. They do not stop the pipeline."""
    alerts = []
    published = realised[realised["published"]] if len(realised) else realised
    if len(published):
        last = published.iloc[-1]
        expected = float(runs.loc[runs["run_date"] == last["run_date"], f"wmape_{last['model']}"].iloc[0])
        if last["realised_wmape"] > config.ERROR_ALERT_RATIO * expected:
            alerts.append(f"error of run {last['run_date']}: {last['realised_wmape']:.1%}, expected {expected:.1%}")
    if abs(change) > config.LEVEL_ALERT:
        alerts.append(f"demand level changed by {change:+.1%} against last year")
    return alerts
