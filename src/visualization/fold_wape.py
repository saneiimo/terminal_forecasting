"""Compare validation WAPE across forecasting pipeline runs by fold."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from ..config import VIZ_FIGSIZE_WIDE
from ..modeling.pipeline import PipelineResult
from .style import (
    apply_visualization_style,
    palette,
    style_axes,
    style_legend,
)


def _fold_month_label(eval_start: pd.Timestamp) -> str:
    """Format a fold's evaluation start as a short month label (e.g. ``Apr-25``)."""
    return pd.Timestamp(eval_start).strftime("%b-%y")


def plot_fold_wape(
    results: list[PipelineResult],
    metric: str = "wape",
    title: str | None = None,
    show: bool = True,
) -> tuple[plt.Figure, plt.Axes]:
    """Line chart of a fold-level metric for one or more ``PipelineResult``s.

    Each result contributes one line, labeled by ``result.model_name``. The
    x-axis lists validation folds in chronological order (earliest
    ``eval_start`` first), with tick labels showing the fold month
    (for example ``Apr-25``).

    Args:
        results: Pipeline outputs to compare. Each must have a non-empty
            ``fold_metrics`` table containing ``fold``, ``eval_start``, and
            ``metric``.
        metric: Column in ``fold_metrics`` to plot. Defaults to ``"wape"``.
        title: Optional chart title. Defaults to a metric-specific label.
        show: If True, call ``plt.show()`` after drawing.

    Returns:
        The matplotlib ``(figure, axes)`` pair.

    Raises:
        ValueError: If ``results`` is empty, a result is missing required
            fold-metric columns, or no fold rows remain to plot.
    """
    apply_visualization_style()

    if not results:
        raise ValueError("results must contain at least one PipelineResult.")

    required_columns = {"fold", "eval_start", metric}
    series_frames: list[pd.DataFrame] = []
    legend_labels: list[str] = []
    seen_label_counts: dict[str, int] = {}

    for result in results:
        fold_metrics = result.fold_metrics
        if fold_metrics is None or fold_metrics.empty:
            raise ValueError(
                f"PipelineResult for model '{result.model_name}' has no fold_metrics."
            )
        missing_columns = required_columns.difference(fold_metrics.columns)
        if missing_columns:
            raise ValueError(
                f"fold_metrics for model '{result.model_name}' is missing "
                f"columns: {sorted(missing_columns)}."
            )

        ordered = fold_metrics.sort_values("eval_start", kind="mergesort").copy()
        label = result.model_name or "model"
        seen_label_counts[label] = seen_label_counts.get(label, 0) + 1
        if seen_label_counts[label] > 1:
            label = f"{label} ({seen_label_counts[label]})"

        series_frames.append(ordered)
        legend_labels.append(label)

    # Shared chronological fold axis: earliest eval_start first.
    fold_starts: dict[str, pd.Timestamp] = {}
    for frame in series_frames:
        for fold_label, eval_start in zip(frame["fold"], frame["eval_start"]):
            fold_key = str(fold_label)
            start_ts = pd.Timestamp(eval_start)
            previous = fold_starts.get(fold_key)
            if previous is None or start_ts < previous:
                fold_starts[fold_key] = start_ts

    fold_order = sorted(fold_starts, key=fold_starts.get)
    if not fold_order:
        raise ValueError("No validation folds available to plot.")

    month_labels = [_fold_month_label(fold_starts[fold_key]) for fold_key in fold_order]
    x_positions = list(range(len(fold_order)))
    colors = palette(len(series_frames))

    fig, ax = plt.subplots(figsize=VIZ_FIGSIZE_WIDE)
    for frame, label, line_color in zip(series_frames, legend_labels, colors):
        metric_by_fold = (
            frame.assign(fold=frame["fold"].astype(str))
            .drop_duplicates(subset=["fold"], keep="last")
            .set_index("fold")[metric]
            .reindex(fold_order)
        )
        ax.plot(
            x_positions,
            metric_by_fold.to_numpy(dtype="float64"),
            marker="o",
            linewidth=2,
            markersize=6,
            color=line_color,
            label=label,
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(month_labels)
    ax.set_xlabel("Validation month")
    ax.set_ylabel(metric.upper() if metric.lower() == metric else metric)
    ax.grid(axis="y", linestyle=":", alpha=0.55)

    chart_title = title or f"Validation {metric.upper()} by fold"
    style_axes(ax, title=chart_title)
    style_legend(ax, loc="best")
    fig.tight_layout()

    if show:
        plt.show()
    return fig, ax
