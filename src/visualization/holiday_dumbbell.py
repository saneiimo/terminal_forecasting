"""Dumbbell charts for holiday volume reduction vs ordinary days."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import VIZ_COLORS
from .style import (
    apply_visualization_style,
    palette,
    style_axes,
    style_legend,
    title_fontproperties,
)

_BASELINE_COLUMN = "None"


def plot_holiday_volume_reduction_dumbbell(
    average_table: pd.DataFrame,
    holiday_types: list | tuple = ("Federal", "Provincial", "Nationwide"),
    baseline_column: str = _BASELINE_COLUMN,
    title: str = "Volume reduction on holidays vs. ordinary days",
) -> pd.DataFrame:
    """Dumbbell plot of % volume reduction by holiday type, per terminal.

    Reduction (%) = (baseline_avg - holiday_avg) / baseline_avg * 100, so a
    positive value means volume drops on that holiday type relative to an
    ordinary (non-holiday) day of the same day_type.

    Args:
        average_table: The average-volume table from
            ``summarize_volume_by_holiday_combination`` (terminals as rows,
            holiday categories as columns).
        holiday_types: Which holiday columns to plot as separate points.
        baseline_column: Column used as the non-holiday reference.
        title: Plot title.

    Returns:
        The reduction-% table that was plotted (terminals x holiday_types).
    """
    apply_visualization_style()

    holiday_types = list(holiday_types)
    missing = [
        column
        for column in [baseline_column, *holiday_types]
        if column not in average_table.columns
    ]
    if missing:
        raise ValueError(f"Columns not found in average_table: {missing}")

    baseline = average_table[baseline_column]
    reduction = (
        average_table[holiday_types].rsub(baseline, axis=0).div(baseline, axis=0) * 100
    )

    terminals = list(reduction.index)
    y_positions = np.arange(len(terminals))
    colors = palette()
    color_by_type = {
        holiday_type: colors[index % len(colors)]
        for index, holiday_type in enumerate(holiday_types)
    }

    fig, ax = plt.subplots(figsize=(10, 0.7 * len(terminals) + 2.2))

    for y, terminal in zip(y_positions, terminals):
        row = reduction.loc[terminal, holiday_types]
        ax.plot(
            [row.min(), row.max()],
            [y, y],
            color=VIZ_COLORS["muted"],
            linewidth=2,
            zorder=1,
        )

    for holiday_type in holiday_types:
        ax.scatter(
            reduction[holiday_type],
            y_positions,
            s=90,
            color=color_by_type[holiday_type],
            label=holiday_type,
            zorder=2,
            edgecolor="white",
            linewidth=0.8,
        )

    ax.axvline(0, color=VIZ_COLORS["neutral"], linestyle="--", linewidth=1)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"Terminal {terminal}" for terminal in terminals])
    ax.invert_yaxis()
    ax.set_xlabel("Volume reduction vs. ordinary day (%)")
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    style_axes(ax)
    ax.set_title(
        title,
        loc="left",
        pad=45,
        fontproperties=title_fontproperties(),
        color=VIZ_COLORS["text"],
    )
    style_legend(
        ax,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=len(holiday_types),
    )

    fig.tight_layout()
    plt.show()

    return reduction
