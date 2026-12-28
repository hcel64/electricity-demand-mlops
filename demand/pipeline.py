"""The weekly job: python -m demand.pipeline

Exit codes: 0 forecast published, 1 stopped by an error, 2 no model beat the baseline.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import date, datetime
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from demand import config, data, evaluate, models, monitor, report


def code_version() -> str:
    """The Git commit, so every forecast can be traced back to its code."""
    if os.getenv("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"][:7]
    answer = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return answer.stdout.strip() or "none"


def load_data(today: date, csv: Path | None) -> pd.Series:
    """Download the data, or read a saved daily file when one is given."""
    if csv is None:
        return data.download(today)
    daily = pd.read_csv(csv, index_col="date", parse_dates=True)["load_gw"].asfreq("D")
    return daily.loc[: pd.Timestamp(today) - pd.Timedelta(days=1)].iloc[-config.HISTORY_DAYS :]


def run(today: date, csv: Path | None = None) -> int:
    forecasts_file, runs_file = config.RESULTS / "forecasts.csv", config.RESULTS / "runs.csv"

    print("1. Data")
    daily, filled = data.validate(load_data(today, csv), today)
    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    daily.to_csv(config.ARTIFACTS / "daily_load.csv")
    print(f"   {len(daily)} days up to {daily.index[-1].date()}, {filled} filled in")

    print("2. Check of past forecasts")
    past, runs = monitor.fill_actuals(monitor.read(forecasts_file), daily), monitor.read(runs_file)
    if len(past):
        past.to_csv(forecasts_file, index=False)
    realised = monitor.realised_errors(past)
    if len(realised):
        realised.to_csv(config.RESULTS / "realised_errors.csv", index=False)
        print(realised.tail(3).to_string(index=False))
    change = monitor.level_change(daily)
    alerts = monitor.find_alerts(realised, runs, change)
    for alert in alerts:
        print(f"   ALERT: {alert}")

    print("3. Backtest")
    tested = [models.SeasonalNaive(), models.Arima(), models.Tft()]
    results = evaluate.backtest(tested, daily)
    scores = evaluate.score(results)
    winner = evaluate.choose(scores)
    for name, value in scores.items():
        print(f"   {name:<6} WMAPE {value:.2%}")

    print("4. Retrain on all data and forecast")
    final = [models.SeasonalNaive(), models.Arima(), models.Tft(epochs=tested[2].info["epochs"])]
    rows = []
    for model in final:
        forecast = model.fit(daily).forecast(daily)
        if forecast.isna().any() or not forecast.between(config.MIN_GW, config.MAX_GW).all():
            raise ValueError(f"{model.name} produced an impossible forecast")
        rows.append(
            pd.DataFrame(
                {
                    "run_date": today.isoformat(),
                    "model": model.name,
                    "date": forecast.index.strftime("%Y-%m-%d"),
                    "forecast_gw": forecast.round(3).to_numpy(),
                    "published": model.name == winner,
                    "actual_gw": float("nan"),
                }
            )
        )
    new = pd.concat(rows, ignore_index=True)

    print("5. Save")
    details = {
        "arima": final[1].info,
        "tft": tested[2].info,
        "libraries": {name: version(name) for name in ("statsmodels", "torch", "pytorch-forecasting")},
    }
    record = {
        "run_date": today.isoformat(),
        "status": "published" if winner else "held",
        "winner": winner or "none",
        **{f"wmape_{name}": round(value, 4) for name, value in scores.items()},
        "last_data_day": daily.index[-1].date().isoformat(),
        "filled_days": filled,
        "level_change": round(change, 4),
        "alerts": "; ".join(alerts),
        "code_version": code_version(),
        "data_hash": hashlib.sha256(daily.round(3).to_csv().encode()).hexdigest()[:12],
        "details": json.dumps(details),
    }
    monitor.save_run(forecasts_file, new[monitor.FORECAST_COLUMNS])
    monitor.save_run(runs_file, pd.DataFrame([record]))
    models.save(final, config.ARTIFACTS)
    report.backtest_chart(results, scores, config.RESULTS / "backtest.png")
    if winner is None:
        print("   HELD: no model beat the baseline, nothing is published")
        return 2
    report.forecast_chart(daily, new, winner, config.RESULTS / "latest_forecast.png")
    print(f"   Published the {winner} forecast for {new['date'].iloc[0]} to {new['date'].iloc[-1]}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="use a saved daily file instead of downloading")
    parser.add_argument("--date", type=date.fromisoformat, help="act as if today were this date")
    arguments = parser.parse_args()
    today = arguments.date or datetime.now(ZoneInfo(config.TIMEZONE)).date()
    try:
        return run(today, arguments.csv)
    except (data.DataError, ValueError, RuntimeError) as error:
        print(f"STOPPED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
