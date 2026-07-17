"""Forecasting models with a shared, pluggable interface."""

from abc import ABC, abstractmethod

import pandas as pd

from ..config import (
    ACTUAL_VOLUME_COLUMN,
    DATE_COLUMN,
    LOCATION_COLUMN,
    SEASONAL_PERIOD_DAYS,
)

# Column name used for model output in the long-format forecast frame.
FORECAST_COLUMN = "forecast"


class ForecastModel(ABC):
    """Interface every forecasting model implements.

    Splitting ``fit`` from ``predict`` keeps the pipeline model-agnostic: it
    can train any subclass on a training frame and request forecasts for an
    arbitrary set of future dates without knowing the model internals.
    """

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> "ForecastModel":
        """Fit the model on a training frame and return ``self``."""

    @abstractmethod
    def predict(
        self,
        history: pd.DataFrame,
        horizon_dates: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """Forecast every terminal for each date in ``horizon_dates``.

        Args:
            history: Observed rows available before the horizon, used to seed
                lag-based forecasts.
            horizon_dates: Sorted future dates to forecast.

        Returns:
            Long-format data with ``date``, ``location``, and ``forecast``
            columns, one row per terminal-date in the horizon.
        """


class SeasonalNaiveModel(ForecastModel):
    """Seasonal-naive forecaster: predict the value one season ago.

    Each forecast reuses the volume ``period_days`` days earlier for the same
    terminal. Forecasts are produced recursively in date order, so once the
    horizon extends beyond one season the model consumes its own earlier
    predictions as the lagged input. A ``period_days`` of seven means "same
    weekday last week" whether or not weekends were dropped, because the lag is
    measured in calendar days.
    """

    def __init__(self, period_days: int = SEASONAL_PERIOD_DAYS) -> None:
        self.period_days = period_days
        # Seasonal naive is memoryless beyond the supplied history, so fit is a
        # no-op; the attribute records the training frame for API symmetry.
        self._is_fitted = False

    def fit(self, train: pd.DataFrame) -> "SeasonalNaiveModel":
        """Record that the model is ready. Seasonal naive learns no parameters."""
        self._is_fitted = True
        return self

    def predict(
        self,
        history: pd.DataFrame,
        horizon_dates: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """Recursively forecast each terminal across the horizon."""
        lag = pd.Timedelta(days=self.period_days)
        horizon_sorted = pd.DatetimeIndex(sorted(pd.unique(horizon_dates)))

        forecasts: list[dict] = []
        for terminal, terminal_history in history.groupby(LOCATION_COLUMN, sort=False):
            # Seed a date -> value lookup from observed history. Recursive
            # forecasts are appended so later horizon days can read them.
            known_values = dict(
                zip(
                    terminal_history[DATE_COLUMN],
                    terminal_history[ACTUAL_VOLUME_COLUMN].astype("float64"),
                )
            )
            for forecast_date in horizon_sorted:
                source_value = known_values.get(forecast_date - lag)
                predicted = 0.0 if source_value is None else source_value
                known_values[forecast_date] = predicted
                forecasts.append(
                    {
                        DATE_COLUMN: forecast_date,
                        LOCATION_COLUMN: terminal,
                        FORECAST_COLUMN: predicted,
                    }
                )

        return pd.DataFrame(forecasts, columns=[DATE_COLUMN, LOCATION_COLUMN, FORECAST_COLUMN])
