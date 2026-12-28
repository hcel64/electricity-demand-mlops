"""The two charts shown in the README."""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"naive": "#9a9a9a", "arima": "#257de0", "tft": "#f47230"}
LABELS = {"naive": "Same day last week", "arima": "Seasonal ARIMA", "tft": "TFT"}
INK, MUTED = "#191919", "#666666"


def clean(axis) -> None:
    """Light frame, quiet labels."""
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#cccccc")
    axis.tick_params(colors=MUTED, labelsize=9, length=0)


def backtest_chart(results: pd.DataFrame, scores: dict[str, float], path: Path) -> None:
    """Daily forecasts of both models next to real demand, and the error of all three."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[3, 1.2], layout="constrained")
    actual = results[results["model"] == "naive"]
    left.plot(pd.to_datetime(actual["date"]), actual["actual_gw"], color=INK, linewidth=2, label="Actual")
    for name in ("arima", "tft"):
        rows = results[results["model"] == name]
        left.plot(
            pd.to_datetime(rows["date"]), rows["forecast_gw"], color=COLORS[name], linewidth=1.6, label=LABELS[name]
        )
    left.set_title("Backtest: 7-day forecasts, GW", loc="left", fontsize=11, color=INK)
    left.grid(axis="y", color="#eeeeee")
    left.legend(frameon=False, fontsize=9, ncols=3, loc="lower left", bbox_to_anchor=(0, -0.24))
    left.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    clean(left)

    names = ["tft", "arima", "naive"]
    bars = right.barh([LABELS[name] for name in names], [scores[name] * 100 for name in names], height=0.5)
    for bar, name in zip(bars, names, strict=True):
        bar.set_color(COLORS[name])
    right.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=9, color=INK)
    right.set_title("WMAPE, lower is better", loc="left", fontsize=11, color=INK)
    right.set_xlim(0, max(scores.values()) * 125)
    right.set_xticks([])
    clean(right)
    right.spines["bottom"].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def forecast_chart(daily: pd.Series, forecasts: pd.DataFrame, winner: str, path: Path) -> None:
    """The last six weeks and the published forecast."""
    recent = daily.iloc[-42:]
    rows = forecasts[forecasts["model"] == winner]
    figure, axis = plt.subplots(figsize=(9, 3.6), layout="constrained")
    axis.plot(recent.index, recent, color=INK, linewidth=2, label="Actual")
    axis.plot(
        pd.to_datetime(rows["date"]), rows["forecast_gw"],
        color=COLORS[winner], linewidth=2, marker="o", markersize=5, label=f"Forecast ({LABELS[winner]})",
    )  # fmt: skip
    title = f"Daily electricity demand in Germany, GW (run of {rows['run_date'].iloc[0]})"
    axis.set_title(title, loc="left", fontsize=11, color=INK)
    axis.grid(axis="y", color="#eeeeee")
    axis.legend(frameon=False, fontsize=9, ncols=2, loc="lower left", bbox_to_anchor=(0, -0.26))
    axis.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    clean(axis)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
