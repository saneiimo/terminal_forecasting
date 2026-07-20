"""End-to-end time-based forecasting pipeline (model- and metric-agnostic)."""

from copy import deepcopy
from dataclasses import dataclass, field

import pandas as pd

from ..config import (
    ACTUAL_VOLUME_COLUMN,
    DATE_COLUMN,
    DEFAULT_VALIDATION_WEEKS,
    FORECAST_END,
    FORECAST_LOWER_COLUMN,
    FORECAST_START,
    FORECAST_UPPER_COLUMN,
    FORECAST_VOLUME_COLUMN,
    IS_MISSING_COLUMN,
    LOCATION_COLUMN,
    TEST_END,
    TEST_START,
)
from .imputation import impute_same_weekday_last_week
from .metrics import evaluate, evaluate_by_group
from .models import FORECAST_COLUMN, ForecastModel, SeasonalNaiveModel
from .splits import DataSplit, generate_monthly_splits, generate_time_based_splits

# Sentinel value accepted by ``terminals`` to select every terminal present
# in the input dataframe instead of an explicit list.
ALL_TERMINALS = "all"

_INTERVAL_COLUMNS = (FORECAST_LOWER_COLUMN, FORECAST_UPPER_COLUMN)


@dataclass
class PipelineResult:
    """Outputs of a forecasting run.

    Attributes:
        data: Working data (filtered, optionally weekend-dropped, imputed) with
            a ``forecast_volume`` column populated for the test window and the
            last validation fold. When intervals are requested and supported,
            ``forecast_lower`` / ``forecast_upper`` are also written for the
            test window.
        fold_metrics: One row per validation fold with its window bounds and
            metric values.
        validation_metrics_mean: Mean of each metric across validation folds,
            pooled across all selected terminals.
        test_metrics: Metrics on the final test window, pooled across all
            selected terminals.
        model_name: Display name of the model that produced this result
            (from ``ForecastModel.name``).
        validation_folds: The validation ``DataSplit`` objects.
        test_split: The final test ``DataSplit``.
        future_forecast: Forecasts for ``[forecast_start, forecast_end]``, a
            horizon with no observed data. Columns are ``date``, ``location``,
            and ``forecast_volume``; interval columns are included when
            requested and supported.
        fold_metrics_by_terminal: One row per (validation fold, terminal) with
            window bounds and metric values, so location-level avg / std /
            median across folds can be computed downstream.
        validation_metrics_by_terminal_mean: Mean of each metric across
            validation folds, broken down by terminal. Indexed by terminal
            with one column per metric.
        test_metrics_by_terminal: Metrics on the final test window, broken
            down by terminal. Indexed by terminal with one column per metric.
    """

    data: pd.DataFrame
    fold_metrics: pd.DataFrame
    validation_metrics_mean: dict[str, float]
    test_metrics: dict[str, float]
    model_name: str = ""
    validation_folds: list[DataSplit] = field(default_factory=list)
    test_split: DataSplit | None = None
    future_forecast: pd.DataFrame = field(default_factory=pd.DataFrame)
    fold_metrics_by_terminal: pd.DataFrame = field(default_factory=pd.DataFrame)
    validation_metrics_by_terminal_mean: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )
    test_metrics_by_terminal: pd.DataFrame = field(default_factory=pd.DataFrame)


def run_forecasting_pipeline(
    dataframe: pd.DataFrame,
    terminals: list | str,
    model: ForecastModel | None = None,
    metric_names: tuple[str, ...] = ("wape", "mae"),
    duration_weeks: int = DEFAULT_VALIDATION_WEEKS,
    step_weeks: int = 1,
    n_splits: int = 3,
    monthly_fold: bool = False,
    drop_weekends: bool = False,
    test_start: str = TEST_START,
    test_end: str = TEST_END,
    forecast_start: str = FORECAST_START,
    forecast_end: str = FORECAST_END,
    return_intervals: bool = False,
    interval_level: float = 0.9,
) -> PipelineResult:
    """Run rolling-origin validation, a final test forecast, and a future forecast.

    Steps: keep only ``terminals`` and sort by date, optionally drop weekend
    rows, impute missing volumes from the same weekday last week, build
    validation folds, then for each fold and the test split fit the model on
    the training rows and forecast its evaluation window. Metrics pool all
    selected terminals and exclude originally-missing days
    (``is_missing == 1``) so scoring reflects genuinely observed volume only.
    Forecasts for the last validation fold and the test window are written to
    ``forecast_volume``. Finally, the model is refit on all available history
    and used to forecast ``[forecast_start, forecast_end]`` -- a horizon with
    no observed data at all.

    When ``monthly_fold`` is False (default), folds are week-based and
    anchored to the fixed ``test_start`` / ``test_end`` window. When
    ``monthly_fold`` is True, the test window is the last complete calendar
    month in the data, each validation fold is one prior calendar month, and
    ``n_splits`` is the number of those months. In that mode
    ``duration_weeks``, ``step_weeks``, ``test_start``, and ``test_end`` are
    ignored.

    When ``return_intervals`` is True and the model sets
    ``supports_uncertainty`` (SARIMA, SARIMAX, ETS), prediction intervals at
    ``interval_level`` (for example ``0.9`` for a 90% interval) are written to
    ``forecast_lower`` / ``forecast_upper`` on the test rows of ``data`` and on
    ``future_forecast``. If the model does not support uncertainty, a message
    is printed and only point forecasts are returned.

    Args:
        dataframe: Calendar-complete data with date, location, actual, and
            ``is_missing`` columns.
        terminals: Terminal identifiers to include in the run, or the string
            ``"all"`` to include every terminal present in ``dataframe``.
        model: Any ``ForecastModel``. A fresh copy is fitted per split so folds
            never share state. Defaults to ``SeasonalNaiveModel``.
        metric_names: Registered metric names to report.
        duration_weeks: Validation window length in weeks. Ignored when
            ``monthly_fold`` is True.
        step_weeks: Week shift between consecutive folds. Ignored when
            ``monthly_fold`` is True.
        n_splits: Number of validation folds (week windows, or calendar months
            when ``monthly_fold`` is True).
        monthly_fold: If True, use calendar-month folds with the last complete
            month as the test set.
        drop_weekends: If True, remove Saturday and Sunday rows before modeling.
        test_start: First date of the final test window (inclusive), as a
            string. Defaults to ``config.TEST_START``. Ignored when
            ``monthly_fold`` is True.
        test_end: Last date of the final test window (inclusive), as a
            string. Defaults to ``config.TEST_END``. Ignored when
            ``monthly_fold`` is True.
        forecast_start: First date of the future forecast horizon (inclusive),
            as a string. Defaults to ``config.FORECAST_START``.
        forecast_end: Last date of the future forecast horizon (inclusive), as
            a string. Defaults to ``config.FORECAST_END``.
        return_intervals: If True, request prediction intervals for the test
            window and future forecast when the model supports them.
        interval_level: Coverage of the prediction interval when
            ``return_intervals`` is True, as a fraction in ``(0, 1)``
            (``0.9`` -> 90% interval). Ignored when intervals are off or
            unsupported.

    Returns:
        A ``PipelineResult`` with the working data, ``model_name``, per-fold
        metrics (pooled and by terminal), mean validation metrics (pooled and
        by terminal), test metrics (pooled and by terminal), and the future
        forecast for ``[forecast_start, forecast_end]``.

    Raises:
        ValueError: If required columns are missing, ``terminals`` is a string
            other than ``"all"``, no terminals match, ``forecast_end`` is
            before ``forecast_start``, or ``interval_level`` is invalid.
    """
    required_columns = {
        DATE_COLUMN,
        LOCATION_COLUMN,
        ACTUAL_VOLUME_COLUMN,
        IS_MISSING_COLUMN,
    }
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            f"Cannot run pipeline. Missing required columns: {sorted(missing_columns)}."
        )

    if model is None:
        model = SeasonalNaiveModel()

    model_name = getattr(model, "name", None) or type(model).__name__
    interval_alpha = _resolve_interval_alpha(
        model, return_intervals, interval_level, model_name
    )

    if isinstance(terminals, str):
        if terminals != ALL_TERMINALS:
            raise ValueError(
                "terminals must be a list of terminal identifiers or the "
                f"string '{ALL_TERMINALS}'. Got: {terminals!r}."
            )
        terminal_strings = set(dataframe[LOCATION_COLUMN].astype(str).unique())
    else:
        terminal_strings = {str(terminal) for terminal in terminals}

    working = dataframe.loc[
        dataframe[LOCATION_COLUMN].astype(str).isin(terminal_strings)
    ].copy()
    if working.empty:
        raise ValueError(
            f"No rows match the requested terminals: {sorted(terminal_strings)}."
        )

    working = working.sort_values([LOCATION_COLUMN, DATE_COLUMN], ignore_index=True)

    if drop_weekends:
        # Monday=0 ... Sunday=6; keep Monday through Friday only.
        working = working.loc[working[DATE_COLUMN].dt.dayofweek < 5].reset_index(
            drop=True
        )

    working = impute_same_weekday_last_week(working)

    if monthly_fold:
        validation_folds, test_split = generate_monthly_splits(
            working,
            n_splits=n_splits,
        )
    else:
        validation_folds, test_split = generate_time_based_splits(
            working,
            duration_weeks=duration_weeks,
            step_weeks=step_weeks,
            n_splits=n_splits,
            test_start=test_start,
            test_end=test_end,
        )

    working[FORECAST_VOLUME_COLUMN] = pd.NA
    if interval_alpha is not None:
        working[FORECAST_LOWER_COLUMN] = pd.NA
        working[FORECAST_UPPER_COLUMN] = pd.NA

    fold_metric_rows: list[dict] = []
    fold_terminal_metric_rows: list[dict] = []
    for fold in validation_folds:
        # Validation folds stay point-forecast only; intervals are for test
        # and the future horizon.
        metrics, metrics_by_terminal, predictions = _forecast_and_score(
            fold, model, metric_names
        )
        fold_metric_rows.append(
            {
                "fold": fold.label,
                "eval_start": fold.eval_start,
                "eval_end": fold.eval_end,
                "n_scored": len(predictions),
                **metrics,
            }
        )
        # Keep one row per terminal for this fold so location-level std / median
        # across folds can be computed from the pipeline result.
        for terminal, terminal_metrics in metrics_by_terminal.iterrows():
            fold_terminal_metric_rows.append(
                {
                    "fold": fold.label,
                    "eval_start": fold.eval_start,
                    "eval_end": fold.eval_end,
                    LOCATION_COLUMN: terminal,
                    **{name: float(terminal_metrics[name]) for name in metric_names},
                }
            )

    # Only the most recent validation fold's point forecasts are written back.
    last_fold = validation_folds[-1]
    _, _, last_fold_predictions = _forecast_and_score(last_fold, model, metric_names)
    working = _write_forecasts(working, last_fold_predictions)

    test_metrics, test_metrics_by_terminal, test_predictions = _forecast_and_score(
        test_split, model, metric_names, alpha=interval_alpha
    )
    working = _write_forecasts(working, test_predictions)

    fold_metrics = pd.DataFrame(fold_metric_rows)
    fold_metrics_by_terminal = pd.DataFrame(fold_terminal_metric_rows)
    validation_metrics_mean = {
        name: float(fold_metrics[name].mean()) for name in metric_names
    }
    # Average each terminal's metrics across folds, so the breakdown mirrors
    # validation_metrics_mean but per terminal instead of pooled.
    validation_metrics_by_terminal_mean = (
        fold_metrics_by_terminal.groupby(LOCATION_COLUMN)[list(metric_names)].mean()
        if not fold_metrics_by_terminal.empty
        else pd.DataFrame(columns=list(metric_names))
    )

    # Refit on every available observation (including the test window) and
    # forecast the horizon that has no observed data at all.
    future_forecast = _forecast_future_horizon(
        working,
        model,
        forecast_start,
        forecast_end,
        drop_weekends,
        alpha=interval_alpha,
    )

    return PipelineResult(
        data=working,
        fold_metrics=fold_metrics,
        validation_metrics_mean=validation_metrics_mean,
        test_metrics=test_metrics,
        model_name=model_name,
        validation_folds=validation_folds,
        test_split=test_split,
        future_forecast=future_forecast,
        fold_metrics_by_terminal=fold_metrics_by_terminal,
        validation_metrics_by_terminal_mean=validation_metrics_by_terminal_mean,
        test_metrics_by_terminal=test_metrics_by_terminal,
    )


def _resolve_interval_alpha(
    model: ForecastModel,
    return_intervals: bool,
    interval_level: float,
    model_name: str,
) -> float | None:
    """Validate interval settings and return statsmodels ``alpha``, or None."""
    if not return_intervals:
        return None

    if not (0.0 < float(interval_level) < 1.0):
        raise ValueError(
            f"interval_level must be between 0 and 1 (exclusive). Got: {interval_level}."
        )

    if not getattr(model, "supports_uncertainty", False):
        print(f"{model_name} does not support uncertainty.")
        return None

    # statsmodels uses alpha = 1 - coverage (0.1 -> 90% interval).
    return 1.0 - float(interval_level)


def _forecast_and_score(
    split: DataSplit,
    model: ForecastModel,
    metric_names: tuple[str, ...],
    alpha: float | None = None,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Fit a fresh model copy on a split and score its evaluation window.

    Returns the pooled metrics and the per-terminal metrics (both computed on
    genuinely observed days only), plus the full prediction frame for the
    evaluation window, aligned to actuals. When ``alpha`` is set and the model
    supports uncertainty, the prediction frame also includes interval columns.
    """
    fitted_model = deepcopy(model).fit(split.train)
    horizon_dates = pd.DatetimeIndex(split.evaluation[DATE_COLUMN].unique())
    predictions = fitted_model.predict(split.train, horizon_dates, alpha=alpha)

    evaluation = split.evaluation[
        [DATE_COLUMN, LOCATION_COLUMN, ACTUAL_VOLUME_COLUMN, IS_MISSING_COLUMN]
    ]
    merged = evaluation.merge(
        predictions, on=[DATE_COLUMN, LOCATION_COLUMN], how="left"
    )

    # Exclude originally-missing days so metrics reflect observed volume only.
    scored = merged.loc[merged[IS_MISSING_COLUMN].eq(0)]
    metrics = evaluate(
        scored[ACTUAL_VOLUME_COLUMN], scored[FORECAST_COLUMN], metric_names
    )
    metrics_by_terminal = evaluate_by_group(
        scored, LOCATION_COLUMN, ACTUAL_VOLUME_COLUMN, FORECAST_COLUMN, metric_names
    )
    return metrics, metrics_by_terminal, merged


def _forecast_future_horizon(
    working: pd.DataFrame,
    model: ForecastModel,
    forecast_start: str,
    forecast_end: str,
    drop_weekends: bool,
    alpha: float | None = None,
) -> pd.DataFrame:
    """Forecast a horizon with no observed data, using all available history.

    A fresh model copy is fit on every row in ``working`` (the full history
    available, including the test window) and asked to forecast each date in
    ``[forecast_start, forecast_end]`` for every terminal present in
    ``working``. If ``drop_weekends`` is True, weekend dates are excluded from
    the horizon to match how the model was trained. When ``alpha`` is set and
    supported, ``forecast_lower`` / ``forecast_upper`` are included.

    Args:
        working: Fully preprocessed data (filtered, optionally
            weekend-dropped, imputed) covering all observed history.
        model: Any ``ForecastModel``; a fresh copy is fit here so this call
            does not share state with validation or test fitting.
        forecast_start: First date of the horizon (inclusive), as a string.
        forecast_end: Last date of the horizon (inclusive), as a string.
        drop_weekends: If True, exclude Saturday and Sunday from the horizon.
        alpha: Optional statsmodels interval alpha (``1 - coverage``).

    Returns:
        A long-format dataframe with ``date``, ``location``, and
        ``forecast_volume`` columns, one row per terminal-date in the horizon.
        Interval columns are present when ``alpha`` is not None.

    Raises:
        ValueError: If ``forecast_end`` is before ``forecast_start``.
    """
    start_ts = pd.Timestamp(forecast_start)
    end_ts = pd.Timestamp(forecast_end)
    if end_ts < start_ts:
        raise ValueError(
            f"forecast_end ({forecast_end}) must not be before forecast_start "
            f"({forecast_start})."
        )

    horizon_dates = pd.date_range(start_ts, end_ts, freq="D")
    if drop_weekends:
        # Monday=0 ... Sunday=6; keep Monday through Friday only.
        horizon_dates = horizon_dates[horizon_dates.dayofweek < 5]

    fitted_model = deepcopy(model).fit(working)
    predictions = fitted_model.predict(
        working, pd.DatetimeIndex(horizon_dates), alpha=alpha
    )

    rename_map = {FORECAST_COLUMN: FORECAST_VOLUME_COLUMN}
    keep_columns = [DATE_COLUMN, LOCATION_COLUMN, FORECAST_COLUMN]
    for column in _INTERVAL_COLUMNS:
        if column in predictions.columns:
            keep_columns.append(column)

    return (
        predictions[keep_columns]
        .rename(columns=rename_map)
        .sort_values([LOCATION_COLUMN, DATE_COLUMN], ignore_index=True)
    )


def _write_forecasts(
    working: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Write forecast (and optional interval) values onto matching rows."""
    working = _write_column(
        working, predictions, source_column=FORECAST_COLUMN, target_column=FORECAST_VOLUME_COLUMN
    )
    for column in _INTERVAL_COLUMNS:
        if column in predictions.columns:
            if column not in working.columns:
                working[column] = pd.NA
            working = _write_column(
                working, predictions, source_column=column, target_column=column
            )
    return working


def _write_column(
    working: pd.DataFrame,
    predictions: pd.DataFrame,
    source_column: str,
    target_column: str,
) -> pd.DataFrame:
    """Write one prediction column onto matching rows of the working frame."""
    lookup = predictions.set_index([DATE_COLUMN, LOCATION_COLUMN])[source_column]
    row_keys = pd.MultiIndex.from_frame(working[[DATE_COLUMN, LOCATION_COLUMN]])
    mapped = lookup.reindex(row_keys)
    working[target_column] = working[target_column].astype("object")
    working.loc[mapped.notna().to_numpy(), target_column] = mapped.dropna().to_numpy()
    return working
