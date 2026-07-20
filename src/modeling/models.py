"""Forecasting models with a shared, pluggable interface."""

import warnings
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel as _StatsmodelsETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ..config import (
    ACTUAL_VOLUME_COLUMN,
    DATE_COLUMN,
    FORECAST_LOWER_COLUMN,
    FORECAST_UPPER_COLUMN,
    LOCATION_COLUMN,
    SEASONAL_PERIOD_DAYS,
)
from ..date_features import add_date_features

# Column names used for model output in the long-format forecast frame.
FORECAST_COLUMN = "forecast"
LOWER_COLUMN = FORECAST_LOWER_COLUMN
UPPER_COLUMN = FORECAST_UPPER_COLUMN


def _clip_nonnegative_interval(
    predicted: float, lower: float, upper: float
) -> tuple[float, float, float]:
    """Clip point and interval forecasts to the non-negative volume domain."""
    predicted = max(0.0, float(predicted))
    lower = max(0.0, float(lower))
    upper = max(0.0, float(upper))
    if lower > upper:
        lower, upper = upper, lower
    predicted = min(max(predicted, lower), upper)
    return predicted, lower, upper

# Default exogenous regressors for ``SARIMAXModel``: calendar / holiday
# indicators produced by ``add_date_features``. Weekly seasonality is already
# handled by the seasonal ARIMA terms when ``s=7``, so day-of-week dummies are
# left out of the default set.
DEFAULT_SARIMAX_EXOG_COLUMNS = (
    "is_nationwide_hol",
    "is_shifted_nationwide",
    "is_obs_nationwide",
    "is_fed_hol",
    "is_shifted_fed",
    "is_obs_fed",
    "is_obs_prov",
    "is_weekend",
    "days_to_nationwide_hol",
    "days_to_fed_hol",
    "days_to_prov_hol",
)


class ForecastModel(ABC):
    """Interface every forecasting model implements.

    Splitting ``fit`` from ``predict`` keeps the pipeline model-agnostic: it
    can train any subclass on a training frame and request forecasts for an
    arbitrary set of future dates without knowing the model internals.

    Every concrete model sets a plain ``name`` attribute such as ``"SARIMA"``
    or ``"ETS"`` (used by ``PipelineResult`` and comparison plots). Pass
    ``name=...`` to any constructor to override the default label.

    Models that can emit prediction intervals set ``supports_uncertainty`` to
    True and honor ``alpha`` in ``predict`` (``alpha=0.1`` -> 90% interval).
    """

    name: str
    supports_uncertainty: bool = False

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> "ForecastModel":
        """Fit the model on a training frame and return ``self``."""

    @abstractmethod
    def predict(
        self,
        history: pd.DataFrame,
        horizon_dates: pd.DatetimeIndex,
        alpha: float | None = None,
    ) -> pd.DataFrame:
        """Forecast every terminal for each date in ``horizon_dates``.

        Args:
            history: Observed rows available before the horizon, used to seed
                lag-based forecasts.
            horizon_dates: Sorted future dates to forecast.
            alpha: If provided and the model supports uncertainty, also return
                ``forecast_lower`` / ``forecast_upper`` for a ``(1 - alpha)``
                prediction interval. Ignored when the model does not support
                uncertainty.

        Returns:
            Long-format data with ``date``, ``location``, and ``forecast``
            columns, one row per terminal-date in the horizon. Interval
            columns are included only when ``alpha`` is set and supported.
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

    def __init__(
        self,
        period_days: int = SEASONAL_PERIOD_DAYS,
        name: str | None = None,
    ) -> None:
        self.period_days = period_days
        self.name = name or "Seasonal Naive"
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
        alpha: float | None = None,
    ) -> pd.DataFrame:
        """Recursively forecast each terminal across the horizon.

        ``alpha`` is accepted for API compatibility but ignored: seasonal
        naive does not support prediction intervals.
        """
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


class SARIMAModel(ForecastModel):
    """Seasonal ARIMA forecaster: fits one statsmodels SARIMAX per terminal.

    This class is pure SARIMA (no exogenous regressors). For holiday / calendar
    covariates use ``SARIMAXModel`` instead. Order notation follows the usual
    SARIMA(p, d, q)(P, D, Q)s convention, where ``s`` is the seasonal period in
    observations (7 for "same weekday last week" when the data is daily).
    Defaults are ``p=1, d=0, q=1, P=1, D=0, Q=1, s=7``; pass any of these as
    keyword arguments to override.

    ``fit`` trains an independent model per terminal so each terminal gets its
    own parameters. ``predict`` relies on each fitted model's own recursive
    multi-step forecast rather than the ``history`` argument, so it assumes
    ``horizon_dates`` is the contiguous continuation of the series each model
    was fit on -- exactly how the pipeline builds validation, test, and
    future-horizon windows.

    By default every terminal shares the same ``(p, d, q)(P, D, Q, s)``
    order. Pass ``orders_by_terminal`` (for example, the output of
    ``select_sarima_orders`` in ``order_selection.py``) to give each terminal
    its own order instead -- terminals missing from that mapping fall back
    to the shared defaults above.

    Supports prediction intervals via ``predict(..., alpha=...)``.
    """

    supports_uncertainty: bool = True

    def __init__(
        self,
        p: int = 1,
        d: int = 0,
        q: int = 1,
        P: int = 1,
        D: int = 0,
        Q: int = 1,
        s: int = SEASONAL_PERIOD_DAYS,
        orders_by_terminal: dict[str, dict] | None = None,
        enforce_stationarity: bool = False,
        enforce_invertibility: bool = False,
        name: str | None = None,
        **sarimax_kwargs,
    ) -> None:
        self.p = p
        self.d = d
        self.q = q
        self.P = P
        self.D = D
        self.Q = Q
        self.s = s
        # Per-terminal overrides, keyed by terminal as a string. Each value is
        # a dict with "order" (p, d, q) and "seasonal_order" (P, D, Q, s).
        self.orders_by_terminal = orders_by_terminal or {}
        self.enforce_stationarity = enforce_stationarity
        self.enforce_invertibility = enforce_invertibility
        self.sarimax_kwargs = sarimax_kwargs
        # One fitted results object per terminal, populated by `fit`.
        self._results_by_terminal: dict[str, object] = {}
        self.name = name or "SARIMA"

    def _order_for_terminal(self, terminal: str) -> tuple[tuple, tuple]:
        """Return the ``(order, seasonal_order)`` pair to use for ``terminal``.

        Falls back to the shared ``self.p/d/q/P/D/Q/s`` defaults if
        ``terminal`` has no entry in ``orders_by_terminal``.
        """
        override = self.orders_by_terminal.get(str(terminal))
        if override is None:
            return (self.p, self.d, self.q), (self.P, self.D, self.Q, self.s)
        return tuple(override["order"]), tuple(override["seasonal_order"])

    def fit(self, train: pd.DataFrame) -> "SARIMAModel":
        """Fit an independent SARIMAX model per terminal in ``train``."""
        self._results_by_terminal = {}
        for terminal, terminal_history in train.groupby(LOCATION_COLUMN, sort=False):
            series = (
                terminal_history.sort_values(DATE_COLUMN)[ACTUAL_VOLUME_COLUMN]
                .astype("float64")
                .reset_index(drop=True)
            )
            order, seasonal_order = self._order_for_terminal(terminal)
            model = SARIMAX(
                series,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=self.enforce_stationarity,
                enforce_invertibility=self.enforce_invertibility,
                **self.sarimax_kwargs,
            )
            with warnings.catch_warnings():
                # Convergence/specification warnings are expected for some
                # terminal-parameter combinations; they don't invalidate fit.
                warnings.simplefilter("ignore")
                self._results_by_terminal[terminal] = model.fit(disp=False)
        return self

    def predict(
        self,
        history: pd.DataFrame,
        horizon_dates: pd.DatetimeIndex,
        alpha: float | None = None,
    ) -> pd.DataFrame:
        """Forecast every fitted terminal across the horizon.

        Each terminal's model produces one multi-step forecast covering
        ``len(horizon_dates)`` steps immediately following its training data,
        which is then paired positionally with the sorted horizon dates.
        Negative predictions (and interval bounds) are clipped to zero since
        volume cannot be negative. When ``alpha`` is set, also returns
        ``forecast_lower`` / ``forecast_upper`` for a ``(1 - alpha)``
        prediction interval.
        """
        horizon_sorted = pd.DatetimeIndex(sorted(pd.unique(horizon_dates)))
        n_steps = len(horizon_sorted)
        include_intervals = alpha is not None

        forecasts: list[dict] = []
        for terminal, results in self._results_by_terminal.items():
            forecast = results.get_forecast(steps=n_steps)
            predicted_mean = np.asarray(forecast.predicted_mean)
            if include_intervals:
                bounds = np.asarray(forecast.conf_int(alpha=alpha))
            else:
                bounds = None
            for step_index, (forecast_date, predicted) in enumerate(
                zip(horizon_sorted, predicted_mean)
            ):
                row = {
                    DATE_COLUMN: forecast_date,
                    LOCATION_COLUMN: terminal,
                    FORECAST_COLUMN: max(0.0, float(predicted)),
                }
                if include_intervals:
                    predicted_clip, lower, upper = _clip_nonnegative_interval(
                        predicted, bounds[step_index, 0], bounds[step_index, 1]
                    )
                    row[FORECAST_COLUMN] = predicted_clip
                    row[LOWER_COLUMN] = lower
                    row[UPPER_COLUMN] = upper
                forecasts.append(row)

        columns = [DATE_COLUMN, LOCATION_COLUMN, FORECAST_COLUMN]
        if include_intervals:
            columns.extend([LOWER_COLUMN, UPPER_COLUMN])
        return pd.DataFrame(forecasts, columns=columns)


class SARIMAXModel(SARIMAModel):
    """Seasonal ARIMA with exogenous regressors (SARIMAX) per terminal.

    Same ``(p, d, q)(P, D, Q)s`` structure as ``SARIMAModel``, plus a linear
    contribution from exogenous columns ``X_t``. By default those columns are
    the holiday / weekend calendar features in ``DEFAULT_SARIMAX_EXOG_COLUMNS``
    (from ``add_date_features``). Pass ``exog_columns`` to choose a different
    subset.

    On ``fit``, missing exogenous columns are built with ``add_date_features``
    when possible. On ``predict``, exogenous values for the horizon are always
    rebuilt from ``horizon_dates`` the same way, so validation, test, and the
    future forecast window all receive known calendar regressors (including
    dates with no observed volume yet).

    Like ``SARIMAModel``, ``predict`` assumes ``horizon_dates`` is the
    contiguous continuation of each terminal's training series. Pass
    ``orders_by_terminal`` to use per-terminal ARIMA orders.

    Supports prediction intervals via ``predict(..., alpha=...)``.
    """

    supports_uncertainty: bool = True

    def __init__(
        self,
        exog_columns: tuple[str, ...] | list[str] | None = None,
        p: int = 1,
        d: int = 0,
        q: int = 1,
        P: int = 1,
        D: int = 0,
        Q: int = 1,
        s: int = SEASONAL_PERIOD_DAYS,
        orders_by_terminal: dict[str, dict] | None = None,
        enforce_stationarity: bool = False,
        enforce_invertibility: bool = False,
        name: str | None = None,
        **sarimax_kwargs,
    ) -> None:
        super().__init__(
            p=p,
            d=d,
            q=q,
            P=P,
            D=D,
            Q=Q,
            s=s,
            orders_by_terminal=orders_by_terminal,
            enforce_stationarity=enforce_stationarity,
            enforce_invertibility=enforce_invertibility,
            name=None,
            **sarimax_kwargs,
        )
        self.exog_columns = tuple(
            DEFAULT_SARIMAX_EXOG_COLUMNS if exog_columns is None else exog_columns
        )
        if not self.exog_columns:
            raise ValueError(
                "exog_columns must contain at least one regressor. "
                "Use SARIMAModel if you want a model without exogenous inputs."
            )
        self.name = name or "SARIMAX"

    def _exog_matrix(
        self,
        dates: pd.Series | pd.DatetimeIndex,
        source: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Build the exogenous design matrix aligned to ``dates``.

        Prefer columns already present on ``source`` (same row order as
        ``dates``). Otherwise construct them with ``add_date_features``.
        """
        date_index = pd.DatetimeIndex(pd.Series(dates).to_numpy())
        if source is not None and set(self.exog_columns).issubset(source.columns):
            exog = (
                source.loc[:, list(self.exog_columns)]
                .astype("float64")
                .reset_index(drop=True)
            )
            if len(exog) != len(date_index):
                raise ValueError(
                    "Exogenous rows must align one-to-one with the endogenous "
                    f"series length ({len(date_index)}), got {len(exog)}."
                )
            return exog

        featured = add_date_features(pd.DataFrame({DATE_COLUMN: date_index}))
        missing_columns = [column for column in self.exog_columns if column not in featured.columns]
        if missing_columns:
            raise ValueError(
                "Cannot build SARIMAX exogenous regressors. Missing columns "
                f"after add_date_features: {missing_columns}. Choose columns "
                "produced by add_date_features, or ensure they are already "
                "present on the training frame."
            )
        return (
            featured.loc[:, list(self.exog_columns)]
            .astype("float64")
            .reset_index(drop=True)
        )

    def fit(self, train: pd.DataFrame) -> "SARIMAXModel":
        """Fit an independent SARIMAX model (with exog) per terminal."""
        self._results_by_terminal = {}
        for terminal, terminal_history in train.groupby(LOCATION_COLUMN, sort=False):
            ordered = terminal_history.sort_values(DATE_COLUMN)
            series = ordered[ACTUAL_VOLUME_COLUMN].astype("float64").reset_index(drop=True)
            exog = self._exog_matrix(ordered[DATE_COLUMN], source=ordered)
            order, seasonal_order = self._order_for_terminal(terminal)
            model = SARIMAX(
                series,
                exog=exog,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=self.enforce_stationarity,
                enforce_invertibility=self.enforce_invertibility,
                **self.sarimax_kwargs,
            )
            with warnings.catch_warnings():
                # Convergence/specification warnings are expected for some
                # terminal-parameter combinations; they don't invalidate fit.
                warnings.simplefilter("ignore")
                self._results_by_terminal[terminal] = model.fit(disp=False)
        return self

    def predict(
        self,
        history: pd.DataFrame,
        horizon_dates: pd.DatetimeIndex,
        alpha: float | None = None,
    ) -> pd.DataFrame:
        """Forecast every fitted terminal across the horizon with future exog.

        Exogenous regressors for ``horizon_dates`` are rebuilt from the
        calendar (via ``add_date_features``), then passed to each terminal's
        ``get_forecast``. Negative predictions (and interval bounds) are
        clipped to zero. When ``alpha`` is set, also returns
        ``forecast_lower`` / ``forecast_upper`` for a ``(1 - alpha)``
        prediction interval.
        """
        horizon_sorted = pd.DatetimeIndex(sorted(pd.unique(horizon_dates)))
        n_steps = len(horizon_sorted)
        exog_future = self._exog_matrix(horizon_sorted)
        include_intervals = alpha is not None

        forecasts: list[dict] = []
        for terminal, results in self._results_by_terminal.items():
            forecast = results.get_forecast(steps=n_steps, exog=exog_future)
            predicted_mean = np.asarray(forecast.predicted_mean)
            if include_intervals:
                bounds = np.asarray(forecast.conf_int(alpha=alpha))
            else:
                bounds = None
            for step_index, (forecast_date, predicted) in enumerate(
                zip(horizon_sorted, predicted_mean)
            ):
                row = {
                    DATE_COLUMN: forecast_date,
                    LOCATION_COLUMN: terminal,
                    FORECAST_COLUMN: max(0.0, float(predicted)),
                }
                if include_intervals:
                    predicted_clip, lower, upper = _clip_nonnegative_interval(
                        predicted, bounds[step_index, 0], bounds[step_index, 1]
                    )
                    row[FORECAST_COLUMN] = predicted_clip
                    row[LOWER_COLUMN] = lower
                    row[UPPER_COLUMN] = upper
                forecasts.append(row)

        columns = [DATE_COLUMN, LOCATION_COLUMN, FORECAST_COLUMN]
        if include_intervals:
            columns.extend([LOWER_COLUMN, UPPER_COLUMN])
        return pd.DataFrame(forecasts, columns=columns)


class ETSModel(ForecastModel):
    """Error-Trend-Seasonal (ETS) exponential smoothing forecaster.

    Fits one ``statsmodels`` ETS model per terminal. Each letter of "ETS" is
    an independently configurable component:

    - ``error``: ``"add"`` or ``"mul"`` -- the innovation/error form.
    - ``trend``: ``"add"``, ``"mul"``, or ``None`` for no trend component.
    - ``seasonal``: ``"add"``, ``"mul"``, or ``None`` for no seasonal
      component.
    - ``damped_trend``: if True, the trend flattens out over the forecast
      horizon instead of continuing linearly/exponentially forever. Only
      valid when ``trend`` is not ``None``.
    - ``seasonal_periods``: length of one seasonal cycle in observations (7
      for weekly seasonality on daily data). Ignored when ``seasonal`` is
      ``None``.

    Defaults are ``error="add", trend="add", seasonal="add",
    damped_trend=False, seasonal_periods=7``, i.e. Holt-Winters' additive
    method. Pass any of these as keyword arguments to pick a different
    specification, for example ``ETSModel(trend=None)`` for simple
    exponential smoothing with seasonality, or ``ETSModel(damped_trend=True)``
    for a damped trend.

    Multiplicative components (``"mul"``) require strictly positive data.
    Imputed rows in this dataset are zero-filled (see ``preprocessing.py``),
    so a terminal with at least one missing day will raise a ``ValueError``
    if ``error``, ``trend``, or ``seasonal`` is ``"mul"`` -- prefer the
    additive defaults unless those rows have been filtered out first.

    ``fit`` trains an independent ETS model per terminal. ``predict`` relies
    on each fitted model's own multi-step forecast rather than the
    ``history`` argument, so it assumes ``horizon_dates`` is the contiguous
    continuation of the series each model was fit on -- exactly how the
    pipeline builds validation, test, and future-horizon windows.

    Supports prediction intervals via ``predict(..., alpha=...)``.
    """

    supports_uncertainty: bool = True

    def __init__(
        self,
        error: str = "add",
        trend: str | None = "add",
        seasonal: str | None = "add",
        damped_trend: bool = False,
        seasonal_periods: int = SEASONAL_PERIOD_DAYS,
        name: str | None = None,
        **ets_kwargs,
    ) -> None:
        self.error = error
        self.trend = trend
        self.seasonal = seasonal
        self.damped_trend = damped_trend
        self.seasonal_periods = seasonal_periods
        self.ets_kwargs = ets_kwargs
        # One fitted results object per terminal, populated by `fit`.
        self._results_by_terminal: dict[str, object] = {}
        self.name = name or "ETS"

    def fit(self, train: pd.DataFrame) -> "ETSModel":
        """Fit an independent ETS model per terminal in ``train``."""
        self._results_by_terminal = {}
        for terminal, terminal_history in train.groupby(LOCATION_COLUMN, sort=False):
            series = (
                terminal_history.sort_values(DATE_COLUMN)[ACTUAL_VOLUME_COLUMN]
                .astype("float64")
                .reset_index(drop=True)
            )
            try:
                # statsmodels validates strictly-positive data for
                # multiplicative components in the constructor itself, not
                # in `.fit()`, so both calls need to be guarded.
                model = _StatsmodelsETSModel(
                    series,
                    error=self.error,
                    trend=self.trend,
                    # A damped trend only makes sense if there is a trend.
                    damped_trend=self.damped_trend if self.trend is not None else False,
                    seasonal=self.seasonal,
                    seasonal_periods=(
                        self.seasonal_periods if self.seasonal is not None else None
                    ),
                    **self.ets_kwargs,
                )
                with warnings.catch_warnings():
                    # Convergence/specification warnings are expected for
                    # some parameter combinations; they don't invalidate fit.
                    warnings.simplefilter("ignore")
                    self._results_by_terminal[terminal] = model.fit(disp=False)
            except ValueError as fit_error:
                # Most commonly a multiplicative component hitting a
                # zero-filled (imputed) day; name the terminal so it's
                # obvious which series needs additive components instead.
                raise ValueError(
                    f"Failed to fit ETS model for terminal '{terminal}': {fit_error}"
                ) from fit_error
        return self

    def predict(
        self,
        history: pd.DataFrame,
        horizon_dates: pd.DatetimeIndex,
        alpha: float | None = None,
    ) -> pd.DataFrame:
        """Forecast every fitted terminal across the horizon.

        Each terminal's model produces one multi-step forecast covering
        ``len(horizon_dates)`` steps immediately following its training data,
        which is then paired positionally with the sorted horizon dates.
        Negative predictions (and interval bounds) are clipped to zero since
        volume cannot be negative. When ``alpha`` is set, also returns
        ``forecast_lower`` / ``forecast_upper`` for a ``(1 - alpha)``
        prediction interval.
        """
        horizon_sorted = pd.DatetimeIndex(sorted(pd.unique(horizon_dates)))
        n_steps = len(horizon_sorted)
        include_intervals = alpha is not None

        forecasts: list[dict] = []
        for terminal, results in self._results_by_terminal.items():
            if include_intervals:
                prediction = results.get_prediction(
                    start=results.nobs,
                    end=results.nobs + n_steps - 1,
                )
                summary = prediction.summary_frame(alpha=alpha)
                predicted_mean = np.asarray(summary["mean"])
                lower_bounds = np.asarray(summary["pi_lower"])
                upper_bounds = np.asarray(summary["pi_upper"])
            else:
                predicted_mean = np.asarray(results.forecast(steps=n_steps))
                lower_bounds = None
                upper_bounds = None

            for step_index, (forecast_date, predicted) in enumerate(
                zip(horizon_sorted, predicted_mean)
            ):
                row = {
                    DATE_COLUMN: forecast_date,
                    LOCATION_COLUMN: terminal,
                    FORECAST_COLUMN: max(0.0, float(predicted)),
                }
                if include_intervals:
                    predicted_clip, lower, upper = _clip_nonnegative_interval(
                        predicted, lower_bounds[step_index], upper_bounds[step_index]
                    )
                    row[FORECAST_COLUMN] = predicted_clip
                    row[LOWER_COLUMN] = lower
                    row[UPPER_COLUMN] = upper
                forecasts.append(row)

        columns = [DATE_COLUMN, LOCATION_COLUMN, FORECAST_COLUMN]
        if include_intervals:
            columns.extend([LOWER_COLUMN, UPPER_COLUMN])
        return pd.DataFrame(forecasts, columns=columns)
