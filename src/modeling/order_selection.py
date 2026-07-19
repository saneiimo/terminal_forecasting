"""Automatic SARIMA order selection, decoupled from the CV/forecast pipeline.

`select_sarima_orders` runs `pmdarima`'s `auto_arima` once per terminal on a
single, leakage-safe training window rather than inside the rolling-origin
loop. `run_forecasting_pipeline` fits the model six times per run (once per
validation fold, a last-fold refit, a test refit, and a future-horizon
refit -- see `pipeline.py`); re-running a full order search on every one of
those fits would be very slow with no accuracy benefit. Instead, search once
here, inspect/report the chosen orders, then reuse them via
`SARIMAModel(orders_by_terminal=...)` so every fit in the pipeline stays a
cheap fixed-order `SARIMAX` fit.
"""

import warnings

import pandas as pd
from pmdarima import auto_arima

from ..config import (
    ACTUAL_VOLUME_COLUMN,
    DATE_COLUMN,
    LOCATION_COLUMN,
    SEASONAL_PERIOD_DAYS,
    TEST_START,
)


def select_sarima_orders(
    dataframe: pd.DataFrame,
    terminals: list | str = "all",
    train_end: str = TEST_START,
    seasonal_period: int = SEASONAL_PERIOD_DAYS,
    max_p: int = 3,
    max_d: int = 1,
    max_q: int = 3,
    max_P: int = 2,
    max_D: int = 1,
    max_Q: int = 2,
    information_criterion: str = "aic",
    stepwise: bool = True,
    seasonal: bool = True,
) -> dict[str, dict]:
    """Search for a good SARIMA order per terminal with ``auto_arima``.

    The search runs on rows strictly before ``train_end`` only, so it never
    sees the validation folds or the test window -- the same leakage
    convention used by ``generate_time_based_splits`` when it builds the test
    split's training data (rows before ``TEST_START``).

    Each terminal is searched independently (its own volume series), so
    terminals can end up with different orders. ``auto_arima``'s stepwise
    search (the default) evaluates a handful of candidate models via a
    greedy search over ``(p, d, q)(P, D, Q)``, guided by
    ``information_criterion``, which is far cheaper than an exhaustive grid.

    Args:
        dataframe: Calendar-complete data with date, location, and actual
            volume columns.
        terminals: Terminal identifiers to search over, or ``"all"`` to use
            every terminal present in ``dataframe``.
        train_end: Rows on or after this date (a string, "YYYY-MM-DD") are
            excluded from the search. Defaults to ``config.TEST_START``.
        seasonal_period: Seasonal period ``m`` (7 for weekly seasonality on
            daily data). Ignored if ``seasonal`` is False.
        max_p: Upper bound on the non-seasonal AR order search.
        max_d: Upper bound on the non-seasonal differencing order search.
        max_q: Upper bound on the non-seasonal MA order search.
        max_P: Upper bound on the seasonal AR order search.
        max_D: Upper bound on the seasonal differencing order search.
        max_Q: Upper bound on the seasonal MA order search.
        information_criterion: Criterion ``auto_arima`` selects on, one of
            ``"aic"``, ``"bic"``, ``"hqic"``, or ``"oob"``.
        stepwise: If True, use the fast greedy stepwise search. If False,
            exhaustively fit every combination within the ranges above, which
            is far slower but checks more candidates.
        seasonal: If True, search seasonal orders too. If False, fit a plain
            (non-seasonal) ARIMA and force the seasonal order to all zeros.

    Returns:
        Mapping from terminal (as a string) to a dict with keys ``"order"``
        (a ``(p, d, q)`` tuple), ``"seasonal_order"`` (a ``(P, D, Q, m)``
        tuple), ``"aic"``, and ``"bic"`` -- so the chosen orders can be
        inspected or reported before being reused.

    Raises:
        ValueError: If ``terminals`` is a string other than ``"all"``, or no
            rows remain after filtering by terminals and ``train_end``.
    """
    if isinstance(terminals, str):
        if terminals != "all":
            raise ValueError(
                "terminals must be a list of terminal identifiers or the "
                f"string 'all'. Got: {terminals!r}."
            )
        terminal_strings = set(dataframe[LOCATION_COLUMN].astype(str).unique())
    else:
        terminal_strings = {str(terminal) for terminal in terminals}

    train_end_ts = pd.Timestamp(train_end)
    search_data = dataframe.loc[
        dataframe[LOCATION_COLUMN].astype(str).isin(terminal_strings)
        & (dataframe[DATE_COLUMN] < train_end_ts)
    ]
    if search_data.empty:
        raise ValueError(
            f"No rows available before {train_end} for terminals "
            f"{sorted(terminal_strings)}."
        )

    selected_orders: dict[str, dict] = {}
    for terminal, terminal_history in search_data.groupby(LOCATION_COLUMN, sort=True):
        series = (
            terminal_history.sort_values(DATE_COLUMN)[ACTUAL_VOLUME_COLUMN]
            .astype("float64")
            .reset_index(drop=True)
        )
        with warnings.catch_warnings():
            # auto_arima routinely emits convergence/specification warnings
            # for candidates it ultimately rejects; they're expected noise.
            warnings.simplefilter("ignore")
            fitted = auto_arima(
                series,
                start_p=1,
                start_q=1,
                max_p=max_p,
                max_d=max_d,
                max_q=max_q,
                start_P=1 if seasonal else 0,
                start_Q=1 if seasonal else 0,
                max_P=max_P if seasonal else 0,
                max_D=max_D if seasonal else 0,
                max_Q=max_Q if seasonal else 0,
                seasonal=seasonal,
                m=seasonal_period if seasonal else 1,
                information_criterion=information_criterion,
                stepwise=stepwise,
                suppress_warnings=True,
                error_action="ignore",
                trace=False,
            )
        selected_orders[str(terminal)] = {
            "order": fitted.order,
            "seasonal_order": fitted.seasonal_order,
            "aic": float(fitted.aic()),
            "bic": float(fitted.bic()),
        }

    return selected_orders


def selected_orders_to_frame(selected_orders: dict[str, dict]) -> pd.DataFrame:
    """Flatten `select_sarima_orders`'s output into a display-friendly table.

    Args:
        selected_orders: Output of `select_sarima_orders`.

    Returns:
        One row per terminal with `order`, `seasonal_order`, `aic`, and
        `bic` columns, indexed by terminal and sorted by terminal.
    """
    return pd.DataFrame.from_dict(selected_orders, orient="index").rename_axis(
        LOCATION_COLUMN
    ).sort_index()
