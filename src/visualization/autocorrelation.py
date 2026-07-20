"""Autocorrelation diagnostics for terminal-level volume time series."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, pacf

from ..config import (
    ACTUAL_VOLUME_COLUMN,
    DATE_COLUMN,
    LOCATION_COLUMN,
    TEST_START,
    VIZ_COLORS,
    VIZ_FIGSIZE_WIDE,
)
from .style import apply_visualization_style, style_axes, style_legend


def plot_terminal_acf_pacf(
    dataframe: pd.DataFrame,
    terminals: list[str | int],
    *,
    one_plot_per_terminal: bool = False,
    drop_weekends: bool = False,
    nlags: int = 30,
    pacf_method: str = "ywm",
    alpha: float | None = 0.05,
    date_column: str = DATE_COLUMN,
    location_column: str = LOCATION_COLUMN,
    volume_column: str = ACTUAL_VOLUME_COLUMN,
    test_start: str = TEST_START,
) -> None:
    """Plot terminal-level ACF and PACF using observations before the test window.

    When ``one_plot_per_terminal`` is False, ACF and PACF are still calculated
    independently for each terminal and then averaged lag by lag.

    Args:
        dataframe: Data containing date, location, and volume columns.
        terminals: Terminal IDs to include.
        one_plot_per_terminal: If True, create a separate ACF/PACF figure for
            each terminal. If False, plot terminal-wise average ACF/PACF.
        drop_weekends: If True, remove Saturday and Sunday before calculation.
        nlags: Maximum number of lags to calculate and plot.
        pacf_method: PACF estimation method passed to ``statsmodels.pacf``.
        alpha: Confidence-interval significance level. Set to None to hide bands.
        date_column: Name of the datetime column.
        location_column: Name of the terminal identifier column.
        volume_column: Name of the volume column.
        test_start: First date excluded from the analysis, formatted
            ``YYYY-MM-DD``.

    Raises:
        ValueError: If required columns are missing, no requested terminals are
            found, or there is insufficient pre-test data for ACF/PACF.
    """
    apply_visualization_style()

    required_columns = {date_column, location_column, volume_column}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}.")

    terminal_strings = {str(terminal) for terminal in terminals}
    data = dataframe.loc[
        dataframe[location_column].astype(str).isin(terminal_strings)
        & (pd.to_datetime(dataframe[date_column]) < pd.Timestamp(test_start))
    ].copy()

    if data.empty:
        raise ValueError(
            "No pre-test observations found for the requested terminals. "
            "Check terminal IDs and test_start."
        )

    data[date_column] = pd.to_datetime(data[date_column])
    if drop_weekends:
        data = data.loc[data[date_column].dt.dayofweek < 5].copy()

    available_terminals = set(data[location_column].astype(str))
    missing_terminals = terminal_strings.difference(available_terminals)
    if missing_terminals:
        raise ValueError(
            "No eligible pre-test data found for terminals: "
            f"{sorted(missing_terminals)}."
        )

    terminal_results: dict[str, dict[str, np.ndarray | None]] = {}
    for terminal, terminal_data in data.groupby(location_column, sort=True):
        series = (
            terminal_data.sort_values(date_column)[volume_column]
            .astype(float)
            .dropna()
            .to_numpy()
        )

        max_supported_lag = min(nlags, len(series) // 2 - 1)
        if max_supported_lag < 1:
            raise ValueError(
                f"Location '{terminal}' has only {len(series)} usable "
                "pre-test observations; at least 4 are needed for PACF."
            )

        if alpha is None:
            acf_values = acf(series, nlags=max_supported_lag, fft=True)
            pacf_values = pacf(
                series,
                nlags=max_supported_lag,
                method=pacf_method,
            )
            acf_confint = pacf_confint = None
        else:
            acf_values, acf_confint = acf(
                series,
                nlags=max_supported_lag,
                fft=True,
                alpha=alpha,
            )
            pacf_values, pacf_confint = pacf(
                series,
                nlags=max_supported_lag,
                method=pacf_method,
                alpha=alpha,
            )

        terminal_results[str(terminal)] = {
            "acf": acf_values,
            "acf_confint": acf_confint,
            "pacf": pacf_values,
            "pacf_confint": pacf_confint,
        }

    if one_plot_per_terminal:
        for terminal, result in terminal_results.items():
            _plot_acf_pacf(
                acf_values=result["acf"],
                pacf_values=result["pacf"],
                acf_confint=result["acf_confint"],
                pacf_confint=result["pacf_confint"],
                title_suffix=f"Location {terminal}",
                drop_weekends=drop_weekends,
            )
        return

    common_nlags = min(len(result["acf"]) - 1 for result in terminal_results.values())
    average_acf = np.mean(
        [result["acf"][: common_nlags + 1] for result in terminal_results.values()],
        axis=0,
    )
    average_pacf = np.mean(
        [result["pacf"][: common_nlags + 1] for result in terminal_results.values()],
        axis=0,
    )

    _plot_acf_pacf(
        acf_values=average_acf,
        pacf_values=average_pacf,
        acf_confint=None,
        pacf_confint=None,
        title_suffix=f"Average across {len(terminal_results)} locations",
        drop_weekends=drop_weekends,
    )


def _plot_acf_pacf(
    acf_values: np.ndarray,
    pacf_values: np.ndarray,
    acf_confint: np.ndarray | None,
    pacf_confint: np.ndarray | None,
    title_suffix: str,
    drop_weekends: bool,
) -> None:
    """Draw a two-panel ACF/PACF figure from calculated statistics."""
    apply_visualization_style()
    lags = np.arange(len(acf_values))
    x_label = "Business-day lag" if drop_weekends else "Calendar-day lag"

    fig, axes = plt.subplots(1, 2, figsize=VIZ_FIGSIZE_WIDE, sharey=True)

    for axis, values, confint, panel_title in [
        (axes[0], acf_values, acf_confint, "ACF"),
        (axes[1], pacf_values, pacf_confint, "PACF"),
    ]:
        axis.vlines(lags, 0, values, color=VIZ_COLORS["primary"], linewidth=1.5)
        axis.scatter(lags, values, color=VIZ_COLORS["primary"], s=22, zorder=3)
        axis.axhline(0, color=VIZ_COLORS["neutral"], linewidth=0.8)

        if confint is not None:
            confidence_bound = confint[:, 1] - values
            axis.fill_between(
                lags,
                -confidence_bound,
                confidence_bound,
                color=VIZ_COLORS["primary"],
                alpha=0.2,
                label="Confidence interval",
            )
            style_legend(axis)

        style_axes(axis, title=f"{panel_title} — {title_suffix}", subtitle=True)
        axis.set_xlabel(x_label)
        axis.set_xlim(-0.5, len(lags) - 0.5)
        axis.grid(axis="y", alpha=0.2)

    axes[0].set_ylabel("Correlation")
    fig.tight_layout()
    plt.show()
