"""Stationarity diagnostics for terminal-level volume time series."""

import pandas as pd
from statsmodels.tsa.stattools import adfuller

from ..config import (
    ACTUAL_VOLUME_COLUMN,
    DATE_COLUMN,
    LOCATION_COLUMN,
    TEST_START,
)


def run_terminal_adf_tests(
    dataframe: pd.DataFrame,
    terminals: list[str | int] | None = None,
    *,
    drop_weekends: bool = False,
    test_start: str = TEST_START,
    regression: str = "c",
    autolag: str | None = "AIC",
    date_column: str = DATE_COLUMN,
    location_column: str = LOCATION_COLUMN,
    volume_column: str = ACTUAL_VOLUME_COLUMN,
) -> pd.DataFrame:
    """Run an Augmented Dickey-Fuller stationarity test for each terminal.

    Only observations strictly before ``test_start`` are used, preventing the
    final test window from influencing exploratory diagnostics.

    The null hypothesis is that the series has a unit root and is
    non-stationary. The alternative hypothesis is that it is stationary.

    Args:
        dataframe: Data containing date, location, and volume columns.
        terminals: Terminal IDs to test. If None, test every available terminal.
        drop_weekends: If True, remove Saturday and Sunday before testing.
        test_start: First date excluded from the test, formatted ``YYYY-MM-DD``.
        regression: Deterministic terms included by ``adfuller``: ``"c"`` for
            a constant, ``"ct"`` for a constant and linear trend, ``"ctt"`` for
            a constant plus linear and quadratic trends, or ``"n"`` for none.
        autolag: Lag-selection method passed to ``adfuller``. Typical choices
            are ``"AIC"``, ``"BIC"``, ``"t-stat"``, or None.
        date_column: Name of the datetime column.
        location_column: Name of the terminal identifier column.
        volume_column: Name of the volume column.

    Returns:
        One row per terminal with the ADF statistic, p-value, lags used,
        observation count, critical values, and a 5%-level conclusion.

    Raises:
        ValueError: If required columns are missing or no observations remain
            after filtering.
    """
    required_columns = {date_column, location_column, volume_column}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}.")

    data = dataframe.copy()
    data[date_column] = pd.to_datetime(data[date_column])
    data = data.loc[data[date_column] < pd.Timestamp(test_start)]

    if terminals is not None:
        terminal_strings = {str(terminal) for terminal in terminals}
        data = data.loc[data[location_column].astype(str).isin(terminal_strings)]

    if drop_weekends:
        data = data.loc[data[date_column].dt.dayofweek < 5]

    if data.empty:
        raise ValueError("No observations remain after applying the filters.")

    results = []
    for terminal, terminal_data in data.groupby(location_column, sort=True):
        series = (
            terminal_data.sort_values(date_column)[volume_column]
            .astype(float)
            .dropna()
        )

        # ADF needs enough data after accommodating autoregressive lags.
        if len(series) < 20:
            results.append(
                {
                    "terminal": terminal,
                    "n_observations": len(series),
                    "adf_statistic": None,
                    "p_value": None,
                    "lags_used": None,
                    "critical_value_1pct": None,
                    "critical_value_5pct": None,
                    "critical_value_10pct": None,
                    "stationary_at_5pct": None,
                    "conclusion_5pct": "Insufficient observations for ADF test",
                }
            )
            continue

        adf_statistic, p_value, lags_used, n_obs, critical_values, _ = adfuller(
            series,
            regression=regression,
            autolag=autolag,
        )
        is_stationary = p_value < 0.05

        results.append(
            {
                "terminal": terminal,
                "n_observations": n_obs,
                "adf_statistic": adf_statistic,
                "p_value": p_value,
                "lags_used": lags_used,
                "critical_value_1pct": critical_values["1%"],
                "critical_value_5pct": critical_values["5%"],
                "critical_value_10pct": critical_values["10%"],
                "stationary_at_5pct": is_stationary,
                "conclusion_5pct": (
                    "Reject H0: likely stationary"
                    if is_stationary
                    else "Do not reject H0: likely non-stationary"
                ),
            }
        )

    return (
        pd.DataFrame(results)
        .sort_values("terminal", key=lambda series: series.astype(str))
        .reset_index(drop=True)
    )
