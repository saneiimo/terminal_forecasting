"""Visualizations for missing terminal-date observations."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from ..config import VIZ_COLORS, VIZ_FIGSIZE_WIDE
from .style import apply_visualization_style, style_axes


def plot_missingness_heatmap(
    dataframe: pd.DataFrame,
    day_type: str = "all",
    include_nationwide_holidays: bool = False,
) -> None:
    """Plot missing terminal-date observations as red dots.

    Args:
        dataframe: Calendar-complete data with date, location, is_missing,
            is_weekend, and nationwide holiday flag columns.
        day_type: Either "weekday", "weekend", or "all".
        include_nationwide_holidays: Whether to include nationwide holidays and
            shifted Monday observations for nationwide holidays on weekends.
    """
    apply_visualization_style()

    required_columns = {
        "date",
        "location",
        "is_missing",
        "is_weekend",
        "is_nationwide_hol",
        "is_shifted_nationwide",
    }
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if day_type not in {"weekday", "weekend", "all"}:
        raise ValueError("day_type must be 'weekday', 'weekend', or 'all'.")

    plot_data = dataframe.copy()

    if day_type == "weekday":
        is_selected_day_type = plot_data["is_weekend"].eq(0)
    elif day_type == "weekend":
        is_selected_day_type = plot_data["is_weekend"].eq(1)
    else:
        is_selected_day_type = pd.Series(True, index=plot_data.index)

    plot_data = plot_data.loc[is_selected_day_type]

    is_nationwide_holiday = plot_data["is_nationwide_hol"].eq(1) | plot_data[
        "is_shifted_nationwide"
    ].eq(1)

    if not include_nationwide_holidays:
        plot_data = plot_data.loc[~is_nationwide_holiday]

    missing_points = plot_data.loc[plot_data["is_missing"].eq(1)]

    terminals = sorted(dataframe["location"].unique(), key=str)
    terminal_to_y = {terminal: index for index, terminal in enumerate(terminals)}

    fig, ax = plt.subplots(figsize=VIZ_FIGSIZE_WIDE)
    ax.scatter(
        missing_points["date"],
        missing_points["location"].map(terminal_to_y),
        color=VIZ_COLORS["alert"],
        s=14,
        alpha=0.85,
        linewidths=0,
    )

    ax.set_xlim(dataframe["date"].min(), dataframe["date"].max())
    ax.set_yticks(range(len(terminals)))
    ax.set_yticklabels([f"Terminal {terminal}" for terminal in terminals])

    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()

    day_type_label = {
        "weekday": "Weekdays",
        "weekend": "Weekends",
        "all": "All days",
    }[day_type]
    title = f"Missing observations — {day_type_label}"
    if include_nationwide_holidays:
        title += ", including nationwide and shifted holidays"

    style_axes(ax, title=title)
    ax.set_xlabel("Date")
    ax.set_ylabel("")
    ax.grid(False)
    ax.spines[["top", "right", "left"]].set_visible(False)

    plt.tight_layout()
    plt.show()
