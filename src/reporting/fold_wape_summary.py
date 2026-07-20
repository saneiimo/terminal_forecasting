"""Summarize validation WAPE from forecasting ``PipelineResult`` objects."""

from __future__ import annotations

import pandas as pd

from ..config import LOCATION_COLUMN
from ..modeling.pipeline import PipelineResult


def summarize_fold_wape(results: list[PipelineResult]) -> pd.DataFrame:
    """Summarize validation WAPE overall and by location across folds.

    For each result, emits one ``Location="all"`` row from pooled
    ``fold_metrics``, then one row per terminal from
    ``fold_metrics_by_terminal`` (Avg / Std / Median of that location's
    fold-level WAPE values).

    Args:
        results: One or more outputs of ``run_forecasting_pipeline``.

    Returns:
        A dataframe with columns ``Model``, ``Location``, ``Avg WAPE``,
        ``Std WAPE``, and ``Median WAPE``.

    Raises:
        ValueError: If ``results`` is empty, a result is missing ``wape`` in
            ``fold_metrics``, or a result lacks ``fold_metrics_by_terminal``
            (re-run the pipeline to regenerate results with the current code).
    """
    if not results:
        raise ValueError("results must contain at least one PipelineResult.")

    rows: list[dict] = []
    for result in results:
        fold_metrics = result.fold_metrics
        if fold_metrics is None or fold_metrics.empty or "wape" not in fold_metrics.columns:
            raise ValueError(
                f"PipelineResult for model '{result.model_name}' is missing "
                "fold_metrics['wape']."
            )

        wape = fold_metrics["wape"]
        rows.append(
            {
                "Model": result.model_name,
                "Location": "all",
                "Avg WAPE": float(wape.mean()),
                "Std WAPE": float(wape.std(ddof=1)),
                "Median WAPE": float(wape.median()),
            }
        )

        by_terminal = getattr(result, "fold_metrics_by_terminal", None)
        if by_terminal is None:
            raise ValueError(
                f"PipelineResult for model '{result.model_name}' has no "
                "fold_metrics_by_terminal. Re-run run_forecasting_pipeline "
                "with the current code so per-fold location metrics are stored."
            )
        if by_terminal.empty or "wape" not in by_terminal.columns:
            raise ValueError(
                f"PipelineResult for model '{result.model_name}' has an empty "
                "or incomplete fold_metrics_by_terminal table."
            )
        if LOCATION_COLUMN not in by_terminal.columns:
            raise ValueError(
                f"fold_metrics_by_terminal for model '{result.model_name}' is "
                f"missing the '{LOCATION_COLUMN}' column."
            )

        for location, location_wape in by_terminal.groupby(LOCATION_COLUMN)["wape"]:
            rows.append(
                {
                    "Model": result.model_name,
                    "Location": location,
                    "Avg WAPE": float(location_wape.mean()),
                    "Std WAPE": float(location_wape.std(ddof=1)),
                    "Median WAPE": float(location_wape.median()),
                }
            )

    return pd.DataFrame(rows)
