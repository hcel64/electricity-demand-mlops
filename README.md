# Weekly Electricity Demand Forecast: a Small MLOps Project

Every week this project downloads new data, checks it, trains two models, compares them, forecasts the next seven days
of electricity demand in Germany and later measures how wrong it was.

**The main aim is the MLOps process, not the most accurate forecast.** The models therefore use a single variable,
past demand. They know nothing about weather or public holidays.

*Prepared with the help of an AI assistant (Claude).*

![Latest forecast](results/latest_forecast.png)

## How it works

| Step | What happens | What stops or warns |
|---|---|---|
| 1. Data | Three years of quarter-hour load, averaged to daily values | Stops on old, missing, duplicated or impossible values |
| 2. Monitoring | Past forecasts are compared with real demand | Warns if the error is over 1.5 times the backtest error, or if the demand level moves by over 10% |
| 3. Backtest | The weekly job is repeated on the last 12 weeks | |
| 4. Publishing rule | The better model is chosen | Nothing is published if neither model beats "same day last week" |
| 5. Retraining | Models are trained again on all data and forecast 7 days | Stops on impossible forecasts |
| 6. Records | Forecasts, errors, settings, code version and data hash are saved | A rerun on the same day adds no duplicates |

## Models

- **Seasonal ARIMA**, the traditional model. Its order is chosen by AIC.
- **Temporal Fusion Transformer (TFT)**, a neural network. It reads the last 28 days. Training stops when the
  validation error stops falling.
- **Same day last week**, the baseline both must beat.

The error measure is WMAPE: the sum of absolute errors divided by the sum of actual values.

## Results

Backtest of the first run on GitHub, 28 December 2026 (12 weeks, 84 days):

| Model | WMAPE |
|---|---|
| Seasonal ARIMA | **4.20%** |
| Same day last week | 4.69% |
| TFT | 4.97% |

The chart below is updated by every weekly run, so its numbers move on from this table.

![Backtest](results/backtest.png)

**The TFT result depends on the machine.** With the same code, data and seed it was 4.34% on an Apple laptop and 4.97% on
the Linux machine of GitHub, once better and once worse than the baseline. ARIMA gave 4.20% on both.

The same test on four separate 12-week periods, run on the laptop with five random seeds for the TFT:

| Period ending | ARIMA | TFT, mean (range) | Same day last week |
|---|---|---|---|
| 27 Dec 2026 | **4.20%** | 4.35% (4.04 to 4.53) | 4.69% |
| 4 Oct 2026 | **2.95%** | 3.03% (2.90 to 3.16) | 3.60% |
| 12 Jul 2026 | **3.32%** | 4.06% (3.91 to 4.22) | 4.75% |
| 19 Apr 2026 | **3.60%** | 4.85% (4.34 to 5.29) | 5.37% |

- On the laptop both models beat the baseline in every period. ARIMA had the lower average error in all four, clearly in two of them.
  With one short series, the larger model brought no gain.
- The settings of the TFT were chosen on the period ending 4 October, so its result there is slightly optimistic.
- **Christmas week is the weak point.** In a replay of 21 to 27 December, all three were about 15% wrong, because none
  of them knows holidays. The monitoring step raised an alert for that week.

## Run it

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m demand.pipeline        # the weekly job, a few minutes, mostly download
pytest                           # tests, no internet needed
```

`forecast_mlops.ipynb` shows the whole project step by step in one file.

## Files

| Path | Content |
|---|---|
| `demand/config.py` | All settings |
| `demand/data.py` | Download and data checks |
| `demand/models.py` | The baseline, ARIMA and TFT |
| `demand/evaluate.py` | WMAPE, backtest, publishing rule |
| `demand/monitor.py` | Forecast records, real errors, alerts |
| `demand/report.py` | Charts |
| `demand/pipeline.py` | The weekly job |
| `tests/` | Tests for data checks, models and the whole job |
| `results/` | Forecasts, run records and charts |

## Limits

- No weather and no holidays, by choice. A forecast for real use would need both.
- The source can revise recent values, so a later download may differ slightly.
- The TFT is not stable: another seed or another type of computer can change its error by more than half a point.
  Averaging several trained networks would be the usual remedy.

## Data and licence

Data: [Energy-Charts.info](https://api.energy-charts.info), Fraunhofer ISE, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes made: quarter-hour load in MW was averaged to daily
values in GW. The downloaded data is not stored in this repository. The files in `results/` contain the daily averages
needed to measure errors.

This is a personal learning project and is not connected to Fraunhofer ISE.
