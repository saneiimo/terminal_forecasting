"""Plot test and/or future forecasts from a ``PipelineResult``."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from ..config import (
    ACTUAL_VOLUME_COLUMN,
    DATE_COLUMN,
    FORECAST_LOWER_COLUMN,
    FORECAST_UPPER_COLUMN,
    FORECAST_VOLUME_COLUMN,
    LOCATION_COLUMN,
    VIZ_FIGSIZE_WIDE,
)
from ..modeling.pipeline import PipelineResult
from .style import (
    apply_visualization_style,
    palette,
    style_axes,
    style_legend,
)

_INTERVAL_FILL_ALPHA = 0.22


def _terminal_sort_key(value):
    value_as_string = str(value)
    return (
        (0, int(value_as_string))
        if value_as_string.isdigit()
        else (1, value_as_string)
    )


def _resolve_locations(
    available: pd.Series | set,
    locations: list | str,
) -> list:
    """Return sorted location IDs from ``locations`` (``"all"`` or a list)."""
    available_strings = {str(location) for location in available}
    if isinstance(locations, str):
        if locations != "all":
            raise ValueError(
                "locations must be a list of terminal identifiers or the "
                f"string 'all'. Got: {locations!r}."
            )
        return sorted(available_strings, key=_terminal_sort_key)

    requested = [str(location) for location in locations]
    missing = [location for location in requested if location not in available_strings]
    if missing:
        raise ValueError(f"Requested locations not found in result: {missing}.")
    return sorted(set(requested), key=_terminal_sort_key)


def _has_interval_columns(frame: pd.DataFrame) -> bool:
    return FORECAST_LOWER_COLUMN in frame.columns and FORECAST_UPPER_COLUMN in frame.columns


def _draw_interval_band(
    ax,
    dates: pd.Series,
    lower: pd.Series,
    upper: pd.Series,
    color: str,
    label: str | None = None,
) -> None:
    """Shade the prediction interval around the forecast line."""
    valid = lower.notna() & upper.notna()
    if not valid.any():
        return
    ax.fill_between(
        dates.loc[valid],
        lower.loc[valid].astype("float64"),
        upper.loc[valid].astype("float64"),
        color=color,
        alpha=_INTERVAL_FILL_ALPHA,
        linewidth=0,
        label=label,
        zorder=1,
    )


def plot_pipeline_forecast(
    result: PipelineResult,
    locations: list | str = "all",
    plot_test: bool = True,
    plot_future: bool = False,
    show_interval: bool = False,
    same_fig: bool = True,
    title: str | None = None,
    show: bool = True,
) -> list[tuple[plt.Figure, plt.Axes]]:
    """Plot test actuals vs forecasts and/or future forecasts from a pipeline run.

    At least one of ``plot_test`` / ``plot_future`` must be True. The x-axis is
    always date. When ``show_interval`` is True, a transparent band is drawn
    between ``forecast_lower`` and ``forecast_upper`` around the forecast line
    (skipped with a printed notice if those columns are absent).

    Args:
        result: Output of ``run_forecasting_pipeline``.
        locations: Terminal IDs to plot, or ``"all"`` for every terminal present
            in the selected windows.
        plot_test: If True, plot actual vs ``forecast_volume`` on the test
            window (from ``result.test_split`` bounds on ``result.data``).
        plot_future: If True, plot ``result.future_forecast``.
        show_interval: If True, shade the prediction interval when available.
        same_fig: If True, draw every selected location on one figure; otherwise
            one figure per location.
        title: Optional title override. Defaults include the model name.
        show: If True, call ``plt.show()`` after each figure is drawn.

    Returns:
        A list of ``(figure, axes)`` pairs (one entry when ``same_fig`` is True,
        otherwise one per location).

    Raises:
        ValueError: If neither window is requested, required result fields are
            missing, or no rows remain for the selected locations.
    """
    apply_visualization_style()

    if not plot_test and not plot_future:
        raise ValueError("At least one of plot_test or plot_future must be True.")

    if result.data is None or result.data.empty:
        raise ValueError("PipelineResult.data is empty.")

    test_frame = pd.DataFrame()
    if plot_test:
        if result.test_split is None:
            raise ValueError(
                "plot_test=True requires result.test_split to identify the test window."
            )
        if FORECAST_VOLUME_COLUMN not in result.data.columns:
            raise ValueError(
                f"PipelineResult.data is missing '{FORECAST_VOLUME_COLUMN}'."
            )
        test_mask = result.data[DATE_COLUMN].between(
            result.test_split.eval_start,
            result.test_split.eval_end,
            inclusive="both",
        )
        test_frame = (
            result.data.loc[test_mask]
            .sort_values([LOCATION_COLUMN, DATE_COLUMN])
            .copy()
        )
        if test_frame.empty:
            raise ValueError("No rows found in the test window of result.data.")

    future_frame = pd.DataFrame()
    if plot_future:
        if result.future_forecast is None or result.future_forecast.empty:
            raise ValueError(
                "plot_future=True requires a non-empty result.future_forecast."
            )
        required_future = {DATE_COLUMN, LOCATION_COLUMN, FORECAST_VOLUME_COLUMN}
        missing_future = required_future.difference(result.future_forecast.columns)
        if missing_future:
            raise ValueError(
                "result.future_forecast is missing columns: "
                f"{sorted(missing_future)}."
            )
        future_frame = result.future_forecast.sort_values(
            [LOCATION_COLUMN, DATE_COLUMN]
        ).copy()

    available_locations: set[str] = set()
    if not test_frame.empty:
        available_locations.update(test_frame[LOCATION_COLUMN].astype(str))
    if not future_frame.empty:
        available_locations.update(future_frame[LOCATION_COLUMN].astype(str))

    terminal_list = _resolve_locations(available_locations, locations)

    if not test_frame.empty:
        test_frame = test_frame.loc[
            test_frame[LOCATION_COLUMN].astype(str).isin(terminal_list)
        ]
    if not future_frame.empty:
        future_frame = future_frame.loc[
            future_frame[LOCATION_COLUMN].astype(str).isin(terminal_list)
        ]

    if (plot_test and test_frame.empty) and (plot_future and future_frame.empty):
        raise ValueError("No rows remain after filtering to the requested locations.")

    if show_interval:
        test_has_interval = (not test_frame.empty) and _has_interval_columns(test_frame)
        future_has_interval = (not future_frame.empty) and _has_interval_columns(
            future_frame
        )
        if plot_test and not test_has_interval and plot_future and not future_has_interval:
            print(
                "show_interval=True but forecast_lower/forecast_upper are missing; "
                "plotting without confidence bands."
            )
        elif plot_test and not test_has_interval and not plot_future:
            print(
                "show_interval=True but test window has no interval columns; "
                "plotting without confidence bands."
            )
        elif plot_future and not future_has_interval and not plot_test:
            print(
                "show_interval=True but future_forecast has no interval columns; "
                "plotting without confidence bands."
            )

    model_label = result.model_name or "model"
    colors = palette(len(terminal_list))
    figures: list[tuple[plt.Figure, plt.Axes]] = []

    def render(ax, terminal_ids: list, colors_for_terminals: list[str]) -> None:
        for terminal_id, color in zip(terminal_ids, colors_for_terminals):
            location_label = f"Location {terminal_id}"

            if plot_test and not test_frame.empty:
                terminal_test = test_frame.loc[
                    test_frame[LOCATION_COLUMN].astype(str).eq(terminal_id)
                ]
                if not terminal_test.empty:
                    ax.plot(
                        terminal_test[DATE_COLUMN],
                        terminal_test[ACTUAL_VOLUME_COLUMN],
                        color=color,
                        linewidth=1.6,
                        linestyle="--",
                        marker="o",
                        markersize=3.5,
                        label=f"{location_label} actual",
                        zorder=3,
                    )
                    ax.plot(
                        terminal_test[DATE_COLUMN],
                        terminal_test[FORECAST_VOLUME_COLUMN],
                        color=color,
                        linewidth=2.0,
                        linestyle="-",
                        marker="o",
                        markersize=3.5,
                        label=f"{location_label} forecast",
                        zorder=4,
                    )
                    if show_interval and _has_interval_columns(terminal_test):
                        _draw_interval_band(
                            ax,
                            terminal_test[DATE_COLUMN],
                            terminal_test[FORECAST_LOWER_COLUMN],
                            terminal_test[FORECAST_UPPER_COLUMN],
                            color=color,
                            label=(
                                f"{location_label} interval"
                                if same_fig or len(terminal_ids) == 1
                                else None
                            ),
                        )

            if plot_future and not future_frame.empty:
                terminal_future = future_frame.loc[
                    future_frame[LOCATION_COLUMN].astype(str).eq(terminal_id)
                ]
                if not terminal_future.empty:
                    future_label = (
                        f"{location_label} future"
                        if plot_test
                        else f"{location_label} forecast"
                    )
                    ax.plot(
                        terminal_future[DATE_COLUMN],
                        terminal_future[FORECAST_VOLUME_COLUMN],
                        color=color,
                        linewidth=2.0,
                        linestyle="-",
                        marker="o",
                        markersize=3.5,
                        label=future_label,
                        zorder=4,
                    )
                    if show_interval and _has_interval_columns(terminal_future):
                        _draw_interval_band(
                            ax,
                            terminal_future[DATE_COLUMN],
                            terminal_future[FORECAST_LOWER_COLUMN],
                            terminal_future[FORECAST_UPPER_COLUMN],
                            color=color,
                            label=f"{location_label} interval",
                        )

        ax.set_xlabel("Date")
        ax.set_ylabel("Volume")
        ax.grid(axis="y", linestyle=":", alpha=0.55)

    def default_title_for(terminal_ids: list) -> str:
        if title is not None:
            return title
        parts = []
        if plot_test:
            parts.append("test actual vs forecast")
        if plot_future:
            parts.append("future forecast")
        window_label = " + ".join(parts)
        if same_fig and len(terminal_ids) > 1:
            return f"{model_label}: {window_label}"
        return f"{model_label} — Location {terminal_ids[0]}: {window_label}"

    if same_fig:
        fig, ax = plt.subplots(figsize=VIZ_FIGSIZE_WIDE)
        render(ax, terminal_list, colors)
        style_axes(ax, title=default_title_for(terminal_list))
        style_legend(ax, loc="best", ncols=min(3, max(1, len(ax.get_legend_handles_labels()[0]))))
        fig.tight_layout()
        figures.append((fig, ax))
        if show:
            plt.show()
    else:
        for terminal_id, color in zip(terminal_list, colors):
            fig, ax = plt.subplots(figsize=VIZ_FIGSIZE_WIDE)
            render(ax, [terminal_id], [color])
            style_axes(
                ax,
                title=default_title_for([terminal_id]),
                subtitle=True,
            )
            style_legend(ax, loc="best")
            fig.tight_layout()
            figures.append((fig, ax))
            if show:
                plt.show()

    return figures
