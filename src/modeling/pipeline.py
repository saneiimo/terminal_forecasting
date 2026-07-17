"""End-to-end time-based forecasting pipeline (model- and metric-agnostic)."""

from copy import deepcopy
from dataclasses import dataclass, field

import pandas as pd

from ..config import (
    ACTUAL_VOLUME_COLUMN,
    DATE_COLUMN,
    DEFAULT_VALIDATION_WEEKS,
    FORECAST_VOLUME_COLUMN,
    IS_MISSING_COLUMN,
    LOCATION_COLUMN,
)
from .imputation import impute_same_weekday_last_week
from .metrics import evaluate
from .models import FORECAST_COLUMN, ForecastModel, SeasonalNaiveModel
from .splits import DataSplit, generate_time_based_splits


@dataclass
class PipelineResult:
    """Outputs of a forecasting run.

    Attributes:
        data: Working data (filtered, optionally weekend-dropped, imputed) with
            a ``forecast_volume`` column populated for the test window and the
            last validation fold.
        fold_metrics: One row per validation fold with its window bounds and
            metric values.
        validation_metrics_mean: Mean of each metric across validation folds.
        test_metrics: Metrics on the final test window.
        validation_folds: The validation ``DataSplit`` objects.
        test_split: The final test ``DataSplit``.
    """

    data: pd.DataFrame
    fold_metrics: pd.DataFrame
    validation_metrics_mean: dict[str, float]
    test_metrics: dict[str, float]
    validation_folds: list[DataSplit] = field(default_factory=list)
    test_split: DataSplit | None = None


def run_forecasting_pipeline(
    dataframe: pd.DataFrame,
    terminals: list,
    model: ForecastModel | None = None,
    metric_names: tuple[str, ...] = ("wape", "mae"),
    duration_weeks: int = DEFAULT_VALIDATION_WEEKS,
    step_weeks: int = 1,
    n_splits: int = 3,
    drop_weekends: bool = False,
) -> PipelineResult:
    """Run rolling-origin validation and a final test forecast.

    Steps: keep only ``terminals`` and sort by date, optionally drop weekend
    rows, impute missing volumes from the same weekday last week, build rolling
    validation folds anchored to the fixed test window, then for each fold and
    the test split fit the model on the training rows and forecast its
    evaluation window. Metrics pool all selected terminals and exclude
    originally-missing days (``is_missing == 1``) so scoring reflects genuinely
    observed volume only. Forecasts for the last validation fold and the test
    window are written to ``forecast_volume``.

    Args:
        dataframe: Calendar-complete data with date, location, actual, and
            ``is_missing`` columns.
        terminals: Terminal identifiers to include in the run.
        model: Any ``ForecastModel``. A fresh copy is fitted per split so folds
            never share state. Defaults to ``SeasonalNaiveModel``.
        metric_names: Registered metric names to report.
        duration_weeks: Validation window length in weeks.
        step_weeks: Week shift between consecutive folds.
        n_splits: Number of validation folds.
        drop_weekends: If True, remove Saturday and Sunday rows before modeling.

    Returns:
        A ``PipelineResult`` with the working data, per-fold metrics, mean
        validation metrics, and test metrics.

    Raises:
        ValueError: If required columns are missing or no terminals match.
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

    validation_folds, test_split = generate_time_based_splits(
        working,
        duration_weeks=duration_weeks,
        step_weeks=step_weeks,
        n_splits=n_splits,
    )

    working[FORECAST_VOLUME_COLUMN] = pd.NA

    fold_metric_rows: list[dict] = []
    for fold in validation_folds:
        metrics, predictions = _forecast_and_score(fold, model, metric_names)
        fold_metric_rows.append(
            {
                "fold": fold.label,
                "eval_start": fold.eval_start,
                "eval_end": fold.eval_end,
                "n_scored": len(predictions),
                **metrics,
            }
        )

    # Only the most recent validation fold's forecasts are written back.
    last_fold = validation_folds[-1]
    _, last_fold_predictions = _forecast_and_score(last_fold, model, metric_names)
    working = _write_forecasts(working, last_fold_predictions)

    test_metrics, test_predictions = _forecast_and_score(
        test_split, model, metric_names
    )
    working = _write_forecasts(working, test_predictions)

    fold_metrics = pd.DataFrame(fold_metric_rows)
    validation_metrics_mean = {
        name: float(fold_metrics[name].mean()) for name in metric_names
    }

    return PipelineResult(
        data=working,
        fold_metrics=fold_metrics,
        validation_metrics_mean=validation_metrics_mean,
        test_metrics=test_metrics,
        validation_folds=validation_folds,
        test_split=test_split,
    )


def _forecast_and_score(
    split: DataSplit,
    model: ForecastModel,
    metric_names: tuple[str, ...],
) -> tuple[dict[str, float], pd.DataFrame]:
    """Fit a fresh model copy on a split and score its evaluation window.

    Returns the pooled metrics (computed on genuinely observed days only) and
    the full prediction frame for the evaluation window, aligned to actuals.
    """
    fitted_model = deepcopy(model).fit(split.train)
    horizon_dates = pd.DatetimeIndex(split.evaluation[DATE_COLUMN].unique())
    predictions = fitted_model.predict(split.train, horizon_dates)

    evaluation = split.evaluation[
        [DATE_COLUMN, LOCATION_COLUMN, ACTUAL_VOLUME_COLUMN, IS_MISSING_COLUMN]
    ]
    merged = evaluation.merge(predictions, on=[DATE_COLUMN, LOCATION_COLUMN], how="left")

    # Exclude originally-missing days so metrics reflect observed volume only.
    scored = merged.loc[merged[IS_MISSING_COLUMN].eq(0)]
    metrics = evaluate(
        scored[ACTUAL_VOLUME_COLUMN], scored[FORECAST_COLUMN], metric_names
    )
    return metrics, merged


def _write_forecasts(
    working: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Write forecast values onto matching rows of the working dataframe."""
    forecast_lookup = predictions.set_index([DATE_COLUMN, LOCATION_COLUMN])[
        FORECAST_COLUMN
    ]
    row_keys = pd.MultiIndex.from_frame(working[[DATE_COLUMN, LOCATION_COLUMN]])
    mapped = forecast_lookup.reindex(row_keys)
    working[FORECAST_VOLUME_COLUMN] = working[FORECAST_VOLUME_COLUMN].astype("object")
    working.loc[mapped.notna().to_numpy(), FORECAST_VOLUME_COLUMN] = mapped.dropna().to_numpy()
    return working
