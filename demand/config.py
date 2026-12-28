"""All settings in one place."""

from pathlib import Path

# Data
API_URL = "https://api.energy-charts.info/public_power"
COUNTRY = "de"
TIMEZONE = "Europe/Berlin"
HISTORY_DAYS = 1095  # three years
MIN_POINTS_PER_DAY = 90  # a full day has 96 quarter-hours (92 or 100 on clock changes)

# Data checks
MIN_GW, MAX_GW = 20.0, 100.0
MAX_MISSING_DAYS = 3
MAX_DATA_AGE_DAYS = 2

# Forecast
HORIZON = 7  # days
SEASON = 7  # weekly cycle
TEST_WEEKS = 12
VALIDATION_WEEKS = 8

# ARIMA: candidate (p, d, q)(P, D, Q, s) orders, the lowest AIC wins
ARIMA_ORDERS = [
    ((1, 0, 0), (0, 1, 1, SEASON)),
    ((1, 0, 1), (0, 1, 1, SEASON)),
    ((2, 0, 1), (0, 1, 1, SEASON)),
    ((1, 0, 1), (1, 1, 1, SEASON)),
]

# TFT
ENCODER_DAYS = 28
HIDDEN_SIZE = 32
ATTENTION_HEADS = 2
DROPOUT = 0.1
LEARNING_RATE = 0.005
BATCH_SIZE = 64
MAX_EPOCHS = 40
PATIENCE = 6
SEED = 42

# Monitoring
ERROR_ALERT_RATIO = 1.5  # realised error / backtest error
LEVEL_ALERT = 0.10  # change in mean demand against the same weeks last year

# Files
RESULTS = Path("results")
ARTIFACTS = Path("artifacts")
