"""Rolling-mean actual-volume time series, optionally with differencing."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import VIZ_FIGSIZE_WIDE, VIZ_COLORS
from .style import (
    apply_visualization_style,
    body_fontproperties,
    palette,
    style_axes,
    style_legend,
)


def plot_rolling_mean_actuals(
    dataframe: pd.DataFrame,
    terminals: str | list = "all",
    window: int = 7,
    same_fig: bool = True,
    include_missing: bool = False,
    difference: bool = False,
    difference_method: str = "lag1",
    seasonal_lag: int = 7,
    show_original: bool = True,
    show_difference: bool = True,
) -> None:
    """Plot the rolling mean of actual volume, optionally alongside a differenced series.

    When ``difference`` is True, each terminal's raw series is differenced
    *first*, and the rolling mean is then computed on that differenced
    series (not the other way around). The differenced rolling mean is
    plotted on a secondary y-axis sharing the same x-axis (date) as the
    original rolling mean. Both lines are solid; the original and difference
    series for a given terminal use two distinct hues from the shared palette.

    Differencing methods (``difference_method``):
        - ``"lag1"``: ``y_t - y_(t-1)``
        - ``"seasonal"``: ``y_t - y_(t-seasonal_lag)`` with fallback multiples
        - ``"weekday_avg"``: ``y_t - (terminal weekday average)``

    Args:
        dataframe: Data containing ``date``, ``location``, ``actual``, and
            ``is_missing``.
        terminals: A list of terminal IDs, or ``"all"`` to use every terminal.
        window: Rolling window size, in days, applied after differencing.
        same_fig: If True, plot every terminal on one shared figure.
        include_missing: If False, exclude ``is_missing == 1`` rows.
        difference: If True, also compute and plot a differenced series.
        difference_method: One of "lag1", "seasonal", "weekday_avg".
        seasonal_lag: Lag (in days) used by the "seasonal" method.
        show_original: Whether to plot the original rolling mean.
        show_difference: Whether to plot the differenced rolling mean.

    Raises:
        ValueError: If inputs are invalid or no rows remain after filtering.
    """
    apply_visualization_style()

    required_columns = {"date", "location", "actual", "is_missing"}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if not isinstance(window, int) or window < 1:
        raise ValueError("window must be a positive integer.")

    if difference:
        if difference_method not in {"lag1", "seasonal", "weekday_avg"}:
            raise ValueError(
                "difference_method must be 'lag1', 'seasonal', or 'weekday_avg'."
            )
        if not isinstance(seasonal_lag, int) or seasonal_lag < 1:
            raise ValueError("seasonal_lag must be a positive integer.")
        if not show_original and not show_difference:
            raise ValueError(
                "At least one of show_original/show_difference must be True "
                "when difference is True."
            )

    plot_data = dataframe.copy()
    if not include_missing:
        plot_data = plot_data.loc[plot_data["is_missing"].eq(0)]

    def terminal_sort_key(value):
        value_as_string = str(value)
        return (
            (0, int(value_as_string))
            if value_as_string.isdigit()
            else (1, value_as_string)
        )

    if isinstance(terminals, str) and terminals.lower() == "all":
        terminal_list = sorted(plot_data["location"].unique(), key=terminal_sort_key)
    else:
        requested_terminals = {str(terminal) for terminal in terminals}
        plot_data = plot_data.loc[
            plot_data["location"].astype(str).isin(requested_terminals)
        ]
        terminal_list = sorted(plot_data["location"].unique(), key=terminal_sort_key)

    if plot_data.empty:
        raise ValueError("No rows remain after applying the filters.")

    def lookup_with_fallback(
        date_indexed_series: pd.Series,
        dates: pd.Series,
        lag_days: int,
        max_multiples: int,
    ) -> np.ndarray:
        looked_up = np.full(len(dates), np.nan)
        for row_index, current_date in enumerate(dates):
            for multiple in range(1, max_multiples + 1):
                lookup_date = current_date - pd.Timedelta(days=lag_days * multiple)
                if lookup_date in date_indexed_series.index:
                    looked_up[row_index] = date_indexed_series.loc[lookup_date]
                    break
        return looked_up

    def compute_difference(terminal_data: pd.DataFrame) -> np.ndarray:
        date_indexed_series = terminal_data.set_index("date")["actual"]

        if difference_method == "lag1":
            lagged = lookup_with_fallback(
                date_indexed_series, terminal_data["date"], lag_days=1, max_multiples=1
            )
            return terminal_data["actual"].to_numpy() - lagged

        if difference_method == "seasonal":
            lagged = lookup_with_fallback(
                date_indexed_series,
                terminal_data["date"],
                lag_days=seasonal_lag,
                max_multiples=3,
            )
            return terminal_data["actual"].to_numpy() - lagged

        weekday = terminal_data["date"].dt.dayofweek
        weekday_average = terminal_data["actual"].groupby(weekday).transform("mean")
        return terminal_data["actual"].to_numpy() - weekday_average.to_numpy()

    series_by_terminal = {}
    for terminal_id in terminal_list:
        terminal_data = (
            plot_data.loc[plot_data["location"].eq(terminal_id)]
            .sort_values("date")
            .reset_index(drop=True)
        )
        dates = terminal_data["date"]
        original_rolling = terminal_data["actual"].rolling(window, min_periods=1).mean()

        difference_rolling = None
        if difference:
            difference_series = compute_difference(terminal_data)
            difference_rolling = pd.Series(difference_series).rolling(
                window, min_periods=1
            ).mean()

        series_by_terminal[terminal_id] = (dates, original_rolling, difference_rolling)

    missing_label = (
        "including missing rows" if include_missing else "excluding missing rows"
    )
    method_label = {
        "lag1": "y_t − y_(t−1)",
        "seasonal": f"y_t − y_(t−{seasonal_lag})",
        "weekday_avg": "y_t − weekday average",
    }.get(difference_method)

    def render(ax, terminal_ids, color_pairs):
        needs_secondary_axis = difference and show_difference and show_original
        ax2 = ax.twinx() if needs_secondary_axis else None
        difference_axis = ax2 if ax2 is not None else ax

        for terminal_id, (original_color, difference_color) in zip(
            terminal_ids, color_pairs
        ):
            dates, original_rolling, difference_rolling = series_by_terminal[terminal_id]

            if show_original:
                ax.plot(
                    dates,
                    original_rolling,
                    color=original_color,
                    linewidth=1.5,
                    label=f"Terminal {terminal_id} (actual)",
                )
            if difference and show_difference:
                difference_axis.plot(
                    dates,
                    difference_rolling,
                    color=difference_color,
                    linewidth=1.5,
                    label=f"Terminal {terminal_id} (difference)",
                )

        ax.set_xlabel("Date")
        if show_original:
            ax.set_ylabel("Rolling mean actual volume")
        if difference and show_difference:
            difference_axis.set_ylabel(
                f"Rolling mean of differenced volume ({method_label})"
            )

        ax.grid(False)
        style_axes(ax)
        if ax2 is not None:
            ax2.spines[["top"]].set_visible(False)
            ax2.spines["right"].set_color(VIZ_COLORS["spine"])
            for label in ax2.get_yticklabels():
                label.set_fontproperties(body_fontproperties())

        handles = ax.get_lines() + (ax2.get_lines() if ax2 is not None else [])
        style_legend(
            ax,
            handles=handles,
            ncols=min(4, len(handles)) or 1,
        )

    colors = palette()
    if same_fig:
        fig, ax = plt.subplots(figsize=VIZ_FIGSIZE_WIDE)
        # Offset pairs so original and difference hues stay distinct.
        color_pairs = [
            (colors[i % len(colors)], colors[(i + 3) % len(colors)])
            for i in range(len(terminal_list))
        ]
        render(ax, terminal_list, color_pairs)
        style_axes(
            ax,
            title=f"{window}-day rolling mean of actual volume ({missing_label})",
        )
        fig.tight_layout()
        plt.show()
    else:
        for terminal_id in terminal_list:
            fig, ax = plt.subplots(figsize=(13, 4.5))
            render(ax, [terminal_id], [(colors[0], colors[1])])
            style_axes(
                ax,
                title=(
                    f"Terminal {terminal_id} — {window}-day rolling mean of "
                    f"actual volume ({missing_label})"
                ),
                subtitle=True,
            )
            fig.tight_layout()
            plt.show()
