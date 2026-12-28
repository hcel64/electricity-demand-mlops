"""The three forecasters. Each one uses past demand only."""

import logging
import warnings
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import EncoderNormalizer
from pytorch_forecasting.metrics import QuantileLoss
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

from demand import config

# PyTorch 2.16 can fail in the LSTM layer on Apple computers ("could not create a primitive").
# Turning this optional CPU speed-up off avoids it.
torch.backends.mkldnn.enabled = False
# The number of threads changes rounding, and with it the trained TFT. One thread keeps runs repeatable.
torch.set_num_threads(1)

for name in ("lightning.pytorch", "lightning.fabric"):
    logging.getLogger(name).setLevel(logging.ERROR)
warnings.filterwarnings("ignore", module="lightning")
warnings.filterwarnings("ignore", module="pytorch_forecasting")


def future_dates(history: pd.Series) -> pd.DatetimeIndex:
    """The days right after the history."""
    return pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=config.HORIZON)


class SeasonalNaive:
    """Baseline: the same weekday last week."""

    name = "naive"

    def fit(self, history: pd.Series) -> "SeasonalNaive":
        self.info = {}
        return self

    def forecast(self, history: pd.Series) -> pd.Series:
        return pd.Series(history.to_numpy()[-config.HORIZON :], index=future_dates(history))


class Arima:
    """Seasonal ARIMA. The order with the lowest AIC is chosen on the training data."""

    name = "arima"

    def fit(self, history: pd.Series) -> "Arima":
        fits = []
        for order, seasonal in config.ARIMA_ORDERS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = SARIMAX(history, order=order, seasonal_order=seasonal).fit(disp=False, maxiter=200)
            if result.mle_retvals["converged"]:
                fits.append((result.aic, order, seasonal, result))
        if not fits:
            raise RuntimeError("No ARIMA candidate converged")
        aic, order, seasonal, self.result = min(fits, key=lambda fit: fit[0])
        residuals = self.result.resid.iloc[2 * config.SEASON :]
        self.info = {
            "order": f"{order}{seasonal}",
            "aic": round(float(aic), 1),
            "adf_p": float(adfuller(history.diff(config.SEASON).dropna(), result_object=True).pvalue),
            "ljung_box_p": float(acorr_ljungbox(residuals, lags=[14])["lb_pvalue"].iloc[0]),
        }
        return self

    def forecast(self, history: pd.Series) -> pd.Series:
        """Keep the fitted parameters and continue from the end of the given history."""
        return self.result.apply(history).forecast(config.HORIZON)


class Tft:
    """Temporal Fusion Transformer with one input: past demand."""

    name = "tft"

    def __init__(self, epochs: int | None = None):
        self.epochs = epochs  # a fixed number of epochs switches validation off

    @staticmethod
    def frame(series: pd.Series) -> pd.DataFrame:
        return pd.DataFrame({"t": np.arange(len(series)), "series": "DE", "load": series.to_numpy(dtype="float32")})

    def fit(self, history: pd.Series) -> "Tft":
        pl.seed_everything(config.SEED, workers=True, verbose=False)
        data = self.frame(history)
        validation_days = 0 if self.epochs else config.VALIDATION_WEEKS * 7
        cut = len(data) - validation_days
        self.dataset = TimeSeriesDataSet(
            data[data["t"] < cut],
            time_idx="t",
            target="load",
            group_ids=["series"],
            min_encoder_length=config.ENCODER_DAYS,
            max_encoder_length=config.ENCODER_DAYS,
            min_prediction_length=config.HORIZON,
            max_prediction_length=config.HORIZON,
            time_varying_unknown_reals=["load"],
            target_normalizer=EncoderNormalizer(),
            add_relative_time_idx=True,  # position in the window, not a calendar feature
        )
        train = self.dataset.to_dataloader(train=True, batch_size=config.BATCH_SIZE, num_workers=0)
        network = TemporalFusionTransformer.from_dataset(
            self.dataset,
            hidden_size=config.HIDDEN_SIZE,
            hidden_continuous_size=config.HIDDEN_SIZE // 2,
            attention_head_size=config.ATTENTION_HEADS,
            dropout=config.DROPOUT,
            learning_rate=config.LEARNING_RATE,
            loss=QuantileLoss([0.1, 0.5, 0.9]),
            log_interval=0,
        )
        options = {
            "accelerator": "cpu",
            "gradient_clip_val": 0.1,
            "logger": False,
            "enable_progress_bar": False,
            "enable_model_summary": False,
        }
        if self.epochs:
            trainer = pl.Trainer(max_epochs=self.epochs, enable_checkpointing=False, **options)
            trainer.fit(network, train)
            self.network = network
            self.info = {"epochs": self.epochs}
        else:
            valid_set = TimeSeriesDataSet.from_dataset(
                self.dataset, data, min_prediction_idx=cut, stop_randomization=True
            )
            valid = valid_set.to_dataloader(train=False, batch_size=256, num_workers=0)
            best = ModelCheckpoint(dirpath=config.ARTIFACTS / "checkpoints", monitor="val_loss")
            stop = EarlyStopping(monitor="val_loss", patience=config.PATIENCE)
            trainer = pl.Trainer(max_epochs=config.MAX_EPOCHS, callbacks=[best, stop], **options)
            trainer.fit(network, train, valid)
            checkpoint = torch.load(best.best_model_path, weights_only=False)
            network.load_state_dict(checkpoint["state_dict"])
            self.network = network
            self.info = {"epochs": checkpoint["epoch"] + 1, "val_loss": round(float(best.best_model_score), 3)}
        self.network.eval()
        return self

    def forecast(self, history: pd.Series) -> pd.Series:
        recent = history.iloc[-config.ENCODER_DAYS :]
        dates = future_dates(history)
        # The library wants rows for the forecast days. They hold a placeholder, never real demand.
        placeholder = pd.Series(float(recent.iloc[-1]), index=dates)
        window = TimeSeriesDataSet.from_dataset(
            self.dataset, self.frame(pd.concat([recent, placeholder])), predict=True, stop_randomization=True
        )
        batch, _ = next(iter(window.to_dataloader(train=False, batch_size=1, num_workers=0)))
        with torch.no_grad():
            quantiles = self.network(batch)["prediction"][0]
        return pd.Series(quantiles[:, 1].numpy().astype(float), index=dates)  # the median


def save(fitted: list, folder: Path) -> None:
    """Store the trained models, so a past forecast can be repeated."""
    for model in fitted:
        if model.name == "arima":
            model.result.save(str(folder / "arima.pkl"))
        elif model.name == "tft":
            settings = model.dataset.get_parameters()
            torch.save({"weights": model.network.state_dict(), "dataset": settings}, folder / "tft.pt")
