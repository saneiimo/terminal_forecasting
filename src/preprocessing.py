"""Preprocessing utilities for terminal-level daily forecasting data."""

import pandas as pd

from .config import (
    ACTUAL_VOLUME_COLUMN,
    DATE_COLUMN,
    IS_MISSING_COLUMN,
    LOCATION_COLUMN,
)


def complete_terminal_calendar(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Add missing daily observations for every terminal in the input data.

    The returned data contains each date from the earliest through latest observed
    date for every terminal. Rows created for missing terminal-date combinations
    receive an actual volume of zero and an ``is_missing`` flag of one. Original
    observations receive an ``is_missing`` flag of zero.

    Args:
        dataframe: Validated output from ``load_forecast_data``.

    Returns:
        A date-sorted dataframe with a complete daily calendar per terminal.

    Raises:
        ValueError: If required columns are absent, data is empty, or a
            terminal-date combination appears more than once.
    """
    required_columns = {DATE_COLUMN, LOCATION_COLUMN, ACTUAL_VOLUME_COLUMN}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            "Cannot complete terminal calendar. Missing required columns: "
            f"{sorted(missing_columns)}."
        )
    if dataframe.empty:
        raise ValueError("Cannot complete terminal calendar for an empty dataframe.")

    duplicate_rows = dataframe.duplicated([DATE_COLUMN, LOCATION_COLUMN], keep=False)
    if duplicate_rows.any():
        examples = (
            dataframe.loc[duplicate_rows, [DATE_COLUMN, LOCATION_COLUMN]]
            .head(5)
            .to_dict("records")
        )
        raise ValueError(
            "Cannot complete terminal calendar because duplicate date-terminal "
            f"rows exist. Examples: {examples}."
        )

    dates = pd.date_range(dataframe[DATE_COLUMN].min(), dataframe[DATE_COLUMN].max())
    terminals = sorted(dataframe[LOCATION_COLUMN].unique())
    complete_index = pd.MultiIndex.from_product(
        [dates, terminals], names=[DATE_COLUMN, LOCATION_COLUMN]
    )

    original_index = dataframe.set_index([DATE_COLUMN, LOCATION_COLUMN]).index
    completed = dataframe.set_index([DATE_COLUMN, LOCATION_COLUMN]).reindex(
        complete_index
    )
    completed[IS_MISSING_COLUMN] = (~complete_index.isin(original_index)).astype("int8")
    completed.loc[completed[IS_MISSING_COLUMN].eq(1), ACTUAL_VOLUME_COLUMN] = 0

    return completed.reset_index().sort_values(
        [LOCATION_COLUMN, DATE_COLUMN], ignore_index=True
    )
