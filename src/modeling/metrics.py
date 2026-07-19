"""Forecast accuracy metrics with a lookup registry for reuse."""

from collections.abc import Callable

import numpy as np
import pandas as pd


def mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Return the mean absolute error between actuals and forecasts."""
    errors = np.abs(np.asarray(y_true, dtype="float64") - np.asarray(y_pred, dtype="float64"))
    if errors.size == 0:
        return float("nan")
    return float(errors.mean())


def wape(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Return the weighted absolute percentage error.

    WAPE is the sum of absolute errors divided by the sum of absolute actuals,
    which stays well defined when individual actuals are zero (unlike MAPE).
    """
    actual = np.asarray(y_true, dtype="float64")
    predicted = np.asarray(y_pred, dtype="float64")
    denominator = np.abs(actual).sum()
    if denominator == 0:
        return float("nan")
    return float(np.abs(actual - predicted).sum() / denominator)


# Registry so new metrics can be added by name without touching the pipeline.
METRIC_REGISTRY: dict[str, Callable[[pd.Series, pd.Series], float]] = {
    "wape": wape,
    "mae": mae,
}


def evaluate(
    y_true: pd.Series,
    y_pred: pd.Series,
    metric_names: tuple[str, ...] = ("wape", "mae"),
) -> dict[str, float]:
    """Compute several registered metrics on pooled actual/forecast series.

    Args:
        y_true: Observed values (already pooled across terminals).
        y_pred: Forecast values aligned to ``y_true``.
        metric_names: Names of metrics to compute; each must be registered in
            ``METRIC_REGISTRY``.

    Returns:
        Mapping of metric name to its value.

    Raises:
        KeyError: If a requested metric name is not registered.
    """
    results: dict[str, float] = {}
    for name in metric_names:
        if name not in METRIC_REGISTRY:
            raise KeyError(
                f"Unknown metric '{name}'. Registered metrics: "
                f"{sorted(METRIC_REGISTRY)}."
            )
        results[name] = METRIC_REGISTRY[name](y_true, y_pred)
    return results


def evaluate_by_group(
    dataframe: pd.DataFrame,
    group_column: str,
    actual_column: str,
    forecast_column: str,
    metric_names: tuple[str, ...] = ("wape", "mae"),
) -> pd.DataFrame:
    """Compute registered metrics separately for each group (for example, terminal).

    This mirrors :func:`evaluate` but scores each group independently instead
    of pooling every row together, so callers can see whether accuracy is
    consistent across groups or driven by a subset of them.

    Args:
        dataframe: Data containing the actual, forecast, and grouping columns.
        group_column: Column identifying the group to score separately.
        actual_column: Column with observed values.
        forecast_column: Column with forecast values.
        metric_names: Names of metrics to compute; each must be registered in
            ``METRIC_REGISTRY``.

    Returns:
        One row per group, indexed by ``group_column`` and sorted by group,
        with one column per requested metric.

    Raises:
        KeyError: If a requested metric name is not registered.
    """
    rows: list[dict] = []
    for group_value, group_data in dataframe.groupby(group_column, sort=True):
        metrics = evaluate(
            group_data[actual_column], group_data[forecast_column], metric_names
        )
        rows.append({group_column: group_value, **metrics})
    return pd.DataFrame(rows, columns=[group_column, *metric_names]).set_index(
        group_column
    )
