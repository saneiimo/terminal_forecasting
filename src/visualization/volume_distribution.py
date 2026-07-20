"""Actual-volume distribution histograms, one panel per terminal."""

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import VIZ_COLORS
from .style import (
    apply_visualization_style,
    style_axes,
    style_figure_title,
    style_legend,
)


def plot_terminal_volume_distribution(
    dataframe: pd.DataFrame,
    terminal: str | int | list[str | int] = "all",
    day_type: str = "weekend",
    bins: int = 30,
    include_missing: bool = False,
    include_fed_holidays: bool = False,
    include_provincial_holidays: bool = False,
    include_nationwide_holidays: bool = False,
    normalize: bool = False,
) -> None:
    """Plot actual-volume distributions for one, several, or all terminals.

    The three holiday toggles are independent, not mutually exclusive: each
    one only controls whether *its own* holiday type is dropped, regardless
    of whether a date also happens to be one of the other types (a date can
    be federal, provincial, and nationwide all at once, for example Canada
    Day in Ontario). Each toggle is inclusive of its shifted (Monday)
    observance -- for example ``include_fed_holidays=True`` keeps both the
    original weekend federal holiday and the Monday it shifts to.

    Args:
        dataframe: Data containing volume, terminal, missingness, and calendar flags.
        terminal: A single terminal ID, a list of terminal IDs to plot side by
            side, or ``"all"`` to plot every terminal found in the data.
        day_type: Either ``"all"``, ``"weekday"`` or ``"weekend"``.
        bins: Number of histogram bins; higher values show more detail.
        include_missing: Whether to include calendar-filled missing observations.
        include_fed_holidays: Whether to include federal-holiday rows (and their
            shifted Monday observations).
        include_provincial_holidays: Whether to include province/territory-specific
            holiday rows (and their shifted Monday observations).
        include_nationwide_holidays: Whether to include nationwide-holiday rows
            (and their shifted Monday observations).
        normalize: If True, standardize each terminal's volume to a z-score
            before plotting.

    Raises:
        ValueError: If required columns are missing, ``day_type``/``bins`` are
            invalid, no rows remain after filtering, or (when ``normalize`` is
            True) a terminal has zero volume variance and cannot be standardized.
    """
    apply_visualization_style()

    required_columns = {
        "location",
        "actual",
        "is_missing",
        "is_weekend",
        "is_fed_hol",
        "is_shifted_fed",
        "is_nationwide_hol",
        "is_shifted_nationwide",
        "is_shifted_prov",
    }
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if day_type not in {"all", "weekday", "weekend"}:
        raise ValueError("day_type must be either 'all', 'weekday' or 'weekend'.")

    if not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer.")

    provincial_holiday_columns = [
        column
        for column in dataframe.columns
        if column.startswith("is_")
        and column.endswith("_hol")
        and len(column[3:-4]) == 2
        and column[3:-4].isupper()
    ]
    if not provincial_holiday_columns:
        raise ValueError("No provincial/territorial holiday flag columns were found.")

    filtered_data = dataframe.copy()

    if not include_missing:
        filtered_data = filtered_data.loc[filtered_data["is_missing"].eq(0)]

    is_federal_holiday = filtered_data["is_fed_hol"].eq(1) | filtered_data[
        "is_shifted_fed"
    ].eq(1)
    is_provincial_holiday = filtered_data[provincial_holiday_columns].eq(1).any(
        axis=1
    ) | filtered_data["is_shifted_prov"].eq(1)
    is_nationwide_holiday = filtered_data["is_nationwide_hol"].eq(1) | filtered_data[
        "is_shifted_nationwide"
    ].eq(1)

    exclude_mask = pd.Series(False, index=filtered_data.index)
    if not include_fed_holidays:
        exclude_mask |= is_federal_holiday
    if not include_provincial_holidays:
        exclude_mask |= is_provincial_holiday
    if not include_nationwide_holidays:
        exclude_mask |= is_nationwide_holiday

    filtered_data = filtered_data.loc[~exclude_mask]
    if day_type != "all":
        is_selected_day_type = (
            filtered_data["is_weekend"].eq(1)
            if day_type == "weekend"
            else filtered_data["is_weekend"].eq(0)
        )
        filtered_data = filtered_data.loc[is_selected_day_type]

    is_all_terminals = isinstance(terminal, str) and terminal.lower() == "all"
    if not is_all_terminals:
        requested_terminals = (
            {str(single_terminal) for single_terminal in terminal}
            if isinstance(terminal, (list, tuple, set))
            else {str(terminal)}
        )
        filtered_data = filtered_data.loc[
            filtered_data["location"].astype(str).isin(requested_terminals)
        ]

    if filtered_data.empty:
        raise ValueError("No rows remain after applying the filters.")

    def terminal_sort_key(value):
        value_as_string = str(value)
        return (
            (0, int(value_as_string))
            if value_as_string.isdigit()
            else (1, value_as_string)
        )

    terminals = sorted(filtered_data["location"].unique(), key=terminal_sort_key)

    if normalize:
        terminal_std = filtered_data.groupby("location")["actual"].std()
        zero_variance_terminals = terminal_std.loc[terminal_std.eq(0)].index.tolist()
        if zero_variance_terminals:
            raise ValueError(
                "Cannot standardize: terminal(s) "
                f"{zero_variance_terminals} have zero volume variance under "
                "the current filters."
            )
        terminal_mean = filtered_data.groupby("location")["actual"].mean()
        filtered_data["_plot_value"] = (
            filtered_data["actual"] - filtered_data["location"].map(terminal_mean)
        ) / filtered_data["location"].map(terminal_std)
    else:
        filtered_data["_plot_value"] = filtered_data["actual"]

    bin_edges = np.histogram_bin_edges(filtered_data["_plot_value"], bins=bins)

    n_rows, n_columns = _choose_grid_layout(len(terminals))

    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(5 * n_columns, 4.5 * n_rows),
        sharex=True,
    )
    axes = np.atleast_1d(axes).ravel()

    value_label = "Standardized volume (z-score)" if normalize else "Actual volume"
    value_format = ",.2f" if normalize else ",.0f"

    for axis, terminal_id in zip(axes, terminals):
        terminal_data = filtered_data.loc[
            filtered_data["location"].eq(terminal_id), "_plot_value"
        ]

        axis.hist(
            terminal_data,
            bins=bin_edges,
            color=VIZ_COLORS["primary"],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.8,
        )

        axis.axvline(
            terminal_data.mean(),
            color=VIZ_COLORS["alert"],
            linewidth=2,
            label=f"Mean: {terminal_data.mean():{value_format}}",
        )
        axis.axvline(
            terminal_data.median(),
            color=VIZ_COLORS["senary"],
            linewidth=2,
            linestyle="--",
            label=f"Median: {terminal_data.median():{value_format}}",
        )

        style_axes(
            axis,
            title=f"Location {terminal_id} (n={len(terminal_data):,})",
            subtitle=True,
        )
        axis.set_xlabel(value_label)
        axis.set_ylabel("Number of days")
        axis.grid(False)
        style_legend(axis)

    for axis in axes[len(terminals) :]:
        axis.remove()

    holiday_description = []
    # if not include_fed_holidays:
    #     holiday_description.append("excluding federal holidays")
    # if not include_provincial_holidays:
    #     holiday_description.append("excluding provincial/territorial holidays")
    # if not include_nationwide_holidays:
    #     holiday_description.append("excluding nationwide holidays")

    subtitle = f" ({', '.join(holiday_description)})" if holiday_description else ""
    normalized_label = ", standardized" if normalize else ""

    style_figure_title(
        fig,
        f"Actual volume distributions — {day_type.capitalize()}s"
        f"{normalized_label}{subtitle}",
    )
    fig.tight_layout()
    plt.show()


def _choose_grid_layout(n_panels: int, max_columns: int = 4) -> tuple[int, int]:
    """Choose a (rows, columns) subplot grid that best fits ``n_panels``."""
    best_layout = None
    best_score = None

    for n_columns in range(1, min(max_columns, n_panels) + 1):
        n_rows = math.ceil(n_panels / n_columns)
        wasted_panels = n_rows * n_columns - n_panels
        squareness = abs(n_rows - n_columns)
        score = (2 * wasted_panels + squareness, n_rows, n_columns)

        if best_score is None or score < best_score:
            best_score = score
            best_layout = (n_rows, n_columns)

    return best_layout
