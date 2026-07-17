"""Volume summary tables by day of week and by nationwide holiday."""

import numpy as np
import pandas as pd

from ..config import (
    ACTUAL_VOLUME_COLUMN,
    DATE_COLUMN,
    IS_MISSING_COLUMN,
    LOCATION_COLUMN,
)
from ..date_features import NATIONWIDE_HOLIDAY_NAMES, get_nationwide_holiday_calendar

_DAY_ORDER = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def summarize_volume_by_day_of_week(
    dataframe: pd.DataFrame,
    include_nationwide_holidays: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summarize actual volume by terminal and day of week.

    Args:
        dataframe: Data containing location, actual, day_name, is_weekend,
            if_nationwide_hol, and if_shifted_hol, such as the output of
            ``add_date_features``.
        include_nationwide_holidays: If False, exclude nationwide holidays and
            their shifted Monday observations from all calculations.

    Returns:
        Three DataFrames indexed by terminal and pivoted by day of week (plus
        combined ``Weekdays``/``Weekends`` columns): average volume, standard
        deviation, and coefficient of variation (standard deviation divided by
        average volume).

    Raises:
        ValueError: If required columns are missing, or if no rows remain
            after applying the holiday filter.
    """
    required_columns = {
        LOCATION_COLUMN,
        ACTUAL_VOLUME_COLUMN,
        "day_name",
        "is_weekend",
        "if_nationwide_hol",
        "if_shifted_hol",
    }
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    output_order = [*_DAY_ORDER, "Weekdays", "Weekends"]

    data = dataframe.copy()

    if not include_nationwide_holidays:
        is_nationwide_or_shifted = data["if_nationwide_hol"].eq(1) | data[
            "if_shifted_hol"
        ].eq(1)
        data = data.loc[~is_nationwide_or_shifted]

    if data.empty:
        raise ValueError("No data remains after applying the holiday filter.")

    terminals = _sorted_terminals(data[LOCATION_COLUMN])

    def calculate_statistics(grouped_data: pd.DataFrame) -> pd.DataFrame:
        """Return average, standard deviation, and coefficient of variation."""
        statistics = grouped_data.groupby(LOCATION_COLUMN)[ACTUAL_VOLUME_COLUMN].agg(
            average="mean",
            standard_deviation="std",
        )
        statistics["standard_deviation"] = statistics["standard_deviation"].fillna(0)
        statistics["coefficient_of_variation"] = (
            statistics["standard_deviation"]
            .div(statistics["average"])
            .replace([np.inf, -np.inf], np.nan)
        )
        return statistics

    # Statistics for individual weekdays.
    day_level_statistics = (
        data.groupby([LOCATION_COLUMN, "day_name"])[ACTUAL_VOLUME_COLUMN]
        .agg(average="mean", standard_deviation="std")
        .reset_index()
    )
    day_level_statistics["standard_deviation"] = day_level_statistics[
        "standard_deviation"
    ].fillna(0)
    day_level_statistics["coefficient_of_variation"] = (
        day_level_statistics["standard_deviation"]
        .div(day_level_statistics["average"])
        .replace([np.inf, -np.inf], np.nan)
    )

    # Combined weekday and weekend statistics.
    weekday_statistics = calculate_statistics(data.loc[data["is_weekend"].eq(0)])
    weekend_statistics = calculate_statistics(data.loc[data["is_weekend"].eq(1)])

    def create_summary_table(metric: str) -> pd.DataFrame:
        """Create one terminal-by-day summary table for a selected metric."""
        day_table = day_level_statistics.pivot(
            index=LOCATION_COLUMN,
            columns="day_name",
            values=metric,
        ).reindex(index=terminals, columns=_DAY_ORDER)

        day_table["Weekdays"] = weekday_statistics[metric].reindex(terminals)
        day_table["Weekends"] = weekend_statistics[metric].reindex(terminals)

        return day_table.reindex(columns=output_order).rename_axis(
            index="Terminal", columns="Day"
        )

    average_table = create_summary_table("average")
    standard_deviation_table = create_summary_table("standard_deviation")
    coefficient_of_variation_table = create_summary_table("coefficient_of_variation")

    return average_table, standard_deviation_table, coefficient_of_variation_table


def summarize_weekday_nationwide_holidays(
    dataframe: pd.DataFrame,
    date_column: str = DATE_COLUMN,
    location_column: str = LOCATION_COLUMN,
    volume_column: str = ACTUAL_VOLUME_COLUMN,
    missing_column: str = IS_MISSING_COLUMN,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize non-missing rows and average volume for nationwide holidays.

    Weekend nationwide holidays are excluded from the output; their shifted
    Monday observations are included instead, matching the ``if_shifted_hol``
    definition used in ``add_date_features``.

    Args:
        dataframe: Data containing ``is_weekend``, ``if_nationwide_hol``, and
            ``if_shifted_hol`` columns, such as the output of
            ``add_date_features``.
        date_column: Name of the parsed datetime column.
        location_column: Name of the terminal identifier column.
        volume_column: Name of the actual volume column.
        missing_column: Name of the calendar-imputation flag column.

    Returns:
        A tuple of (non_missing_count_table, average_actual_table). Both are
        indexed by terminal and pivoted by nationwide holiday name, in
        chronological order.

    Raises:
        ValueError: If required columns are missing from the dataframe.
    """
    required_columns = {
        date_column,
        location_column,
        volume_column,
        missing_column,
        "is_weekend",
        "if_nationwide_hol",
        "if_shifted_hol",
    }
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    data = dataframe.copy()
    data[date_column] = pd.to_datetime(data[date_column])
    data["_calendar_date"] = data[date_column].dt.date

    years = range(
        data[date_column].dt.year.min(),
        data[date_column].dt.year.max() + 1,
    )
    # Reuse the single source of truth for nationwide holiday naming so this
    # report always matches the if_nationwide_hol/if_shifted_hol flags.
    nationwide_holiday_calendar = get_nationwide_holiday_calendar(list(years))

    # Keep weekday holiday dates. Actual weekend holidays are excluded, while
    # shifted Monday dates are retained because they are weekdays.
    weekday_holiday_data = data.loc[
        data["if_nationwide_hol"].eq(1) & data["is_weekend"].eq(0)
    ].copy()

    weekday_holiday_data["holiday_type"] = weekday_holiday_data["_calendar_date"].map(
        nationwide_holiday_calendar
    )

    # Retain original rows only for both summary tables.
    observed_holiday_data = weekday_holiday_data.loc[
        weekday_holiday_data[missing_column].eq(0)
    ].copy()

    terminals = _sorted_terminals(data[location_column])

    non_missing_count_table = (
        observed_holiday_data.pivot_table(
            index=location_column,
            columns="holiday_type",
            values=volume_column,
            aggfunc="size",
            fill_value=0,
        )
        .reindex(index=terminals, columns=NATIONWIDE_HOLIDAY_NAMES, fill_value=0)
        .rename_axis(index="Terminal", columns="Nationwide holiday")
    )

    average_actual_table = (
        observed_holiday_data.pivot_table(
            index=location_column,
            columns="holiday_type",
            values=volume_column,
            aggfunc="mean",
        )
        .reindex(index=terminals, columns=NATIONWIDE_HOLIDAY_NAMES)
        .rename_axis(index="Terminal", columns="Nationwide holiday")
    )

    return non_missing_count_table, average_actual_table


def _sorted_terminals(location_values: pd.Series) -> list:
    """Sort terminal identifiers numerically when possible, else alphabetically."""

    def terminal_sort_key(value):
        value_as_string = str(value)
        return (
            (0, int(value_as_string))
            if value_as_string.isdigit()
            else (1, value_as_string)
        )

    return sorted(location_values.unique(), key=terminal_sort_key)
