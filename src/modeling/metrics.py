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
