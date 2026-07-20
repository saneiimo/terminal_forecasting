"""Weekday/weekend average volume bars with uncertainty bands."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import VIZ_COLORS, VIZ_FIGSIZE_WIDE
from .style import apply_visualization_style, style_axes, style_legend


def plot_terminal_volume_bands(
    dataframe: pd.DataFrame,
    include_missing: bool = False,
    std_multiplier: float = 2,
    include_fed_holidays: bool = False,
    include_provincial_holidays: bool = False,
    same_fig: bool = True,
) -> pd.DataFrame:
    """Plot weekday/weekend average volumes and return terminal-level statistics.

    Args:
        dataframe: Data containing actual volume, missingness, weekend, federal
            holiday, and provincial/territorial holiday columns.
        include_missing: If False, use original observations only
            (`is_missing == 0`). If True, also include calendar-filled rows.
        std_multiplier: Number of standard deviations represented by error bars.
        include_fed_holidays: Whether to retain federal-holiday rows.
        include_provincial_holidays: Whether to retain province/territory-specific
            holiday rows.
        same_fig: If True, plot weekday and weekend bars beside each other.

    Returns:
        A DataFrame with weekday/weekend observation counts, mean, standard
        deviation, and coefficient of variation (`std / mean`) per terminal.
    """
    apply_visualization_style()

    required_columns = {
        "location",
        "actual",
        "is_missing",
        "is_weekend",
        "is_fed_hol",
    }
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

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

    plot_data = dataframe.copy()

    if not include_missing:
        plot_data = plot_data.loc[plot_data["is_missing"].eq(0)]

    is_federal_holiday = plot_data["is_fed_hol"].eq(1)
    is_provincial_only_holiday = (
        plot_data[provincial_holiday_columns].eq(1).any(axis=1) & ~is_federal_holiday
    )

    if not include_fed_holidays:
        plot_data = plot_data.loc[~is_federal_holiday]

    if not include_provincial_holidays:
        plot_data = plot_data.loc[~is_provincial_only_holiday]

    weekday_data = plot_data.loc[plot_data["is_weekend"].eq(0)]
    weekend_data = plot_data.loc[plot_data["is_weekend"].eq(1)]

    if weekday_data.empty or weekend_data.empty:
        raise ValueError(
            "No data remains for either weekday or weekend plotting after filters."
        )

    def summarize(data: pd.DataFrame) -> pd.DataFrame:
        summary = data.groupby("location", as_index=True).agg(
            observations=("actual", "size"),
            mean_volume=("actual", "mean"),
            std_volume=("actual", "std"),
            max_volume=("actual", "max"),
        )
        summary["std_volume"] = summary["std_volume"].fillna(0)
        summary["coefficient_of_variation"] = (
            summary["std_volume"]
            .div(summary["mean_volume"])
            .replace([np.inf, -np.inf], np.nan)
        )
        return summary

    weekday_summary = summarize(weekday_data)
    weekend_summary = summarize(weekend_data)

    def terminal_sort_key(terminal):
        terminal_string = str(terminal)
        return (
            (0, int(terminal_string))
            if terminal_string.isdigit()
            else (1, terminal_string)
        )

    terminals = sorted(
        set(weekday_summary.index) | set(weekend_summary.index),
        key=terminal_sort_key,
    )

    weekday_plot = weekday_summary.reindex(terminals)
    weekend_plot = weekend_summary.reindex(terminals)

    def add_bars(ax, positions, summary, bar_color, label=None, width=0.6):
        means = summary["mean_volume"].to_numpy()
        standard_deviations = summary["std_volume"].to_numpy()

        upper_error = std_multiplier * standard_deviations
        lower_error = np.minimum(means, upper_error)

        ax.bar(
            positions,
            means,
            width=width,
            color=bar_color,
            alpha=0.9,
            label=label,
            yerr=np.vstack([lower_error, upper_error]),
            capsize=4,
            error_kw={"ecolor": VIZ_COLORS["neutral"], "elinewidth": 1.2},
        )

    weekday_color = VIZ_COLORS["primary"]
    weekend_color = VIZ_COLORS["secondary"]
    x_positions = np.arange(len(terminals))

    holiday_filters = []
    # if not include_fed_holidays:
    #     holiday_filters.append("excluding federal holidays")
    # if not include_provincial_holidays:
    #     holiday_filters.append("excluding provincial/territorial holidays")

    subtitle = f" ({', '.join(holiday_filters)})" if holiday_filters else ""

    if same_fig:
        fig, ax = plt.subplots(figsize=VIZ_FIGSIZE_WIDE)
        width = 0.38

        add_bars(
            ax,
            x_positions - width / 2,
            weekday_plot,
            weekday_color,
            label="Weekdays",
            width=width,
        )
        add_bars(
            ax,
            x_positions + width / 2,
            weekend_plot,
            weekend_color,
            label="Weekends",
            width=width,
        )
        if std_multiplier > 0:
            title_text = f"Average volume by location (mean ± {std_multiplier} SD)"
        else:
            title_text = f"Average volume by location"
        style_axes(
            ax,
            title=f"{title_text}{subtitle}",
        )
        ax.set_xlabel("Location")
        ax.set_ylabel("Average actual volume")
        ax.set_xticks(x_positions, terminals)
        style_legend(ax)
        ax.grid(False)
        fig.tight_layout()
        plt.show()
    else:
        for summary, day_label, bar_color in [
            (weekday_plot, "Weekdays", weekday_color),
            (weekend_plot, "Weekends", weekend_color),
        ]:
            fig, ax = plt.subplots(figsize=(11, 5))
            add_bars(ax, x_positions, summary, bar_color)
            style_axes(
                ax,
                title=(
                    f"{day_label}: average volume by location "
                    f"(mean ± {std_multiplier} SD){subtitle}"
                ),
                subtitle=True,
            )
            ax.set_xlabel("Location")
            ax.set_ylabel("Average actual volume")
            ax.set_xticks(x_positions, terminals)
            ax.grid(False)
            fig.tight_layout()
            plt.show()

    report = (
        weekday_summary.rename(
            columns={
                "observations": "weekday_observations",
                "mean_volume": "weekday_mean",
                "std_volume": "weekday_std",
                "max_volume": "weekday_max",
                "coefficient_of_variation": "weekday_coefficient_of_variation",
            }
        )
        .join(
            weekend_summary.rename(
                columns={
                    "observations": "weekend_observations",
                    "mean_volume": "weekend_mean",
                    "std_volume": "weekend_std",
                    "max_volume": "weekend_max",
                    "coefficient_of_variation": "weekend_coefficient_of_variation",
                }
            ),
            how="outer",
        )
        .reindex(terminals)
        .reset_index()
        .rename(columns={"index": "location"})
    )

    return report
