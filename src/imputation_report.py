"""Reporting utilities for calendar-imputed terminal data."""

import pandas as pd

from .config import DATE_COLUMN, IS_MISSING_COLUMN, LOCATION_COLUMN
from .date_features import add_date_features


def create_imputation_report(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Summarize total, working, and non-working imputed days per terminal.

    A working day is a date that is neither a weekend nor a Canadian federal
    holiday. The input must be the output of ``complete_terminal_calendar`` so
    each terminal has one row for every date in the global date range.

    Args:
        dataframe: Calendar-complete terminal data containing ``is_missing``.

    Returns:
        One row per terminal with date-range counts, imputed-day counts, and
        percentages. Percentage columns are reported on a 0--100 scale.

    Raises:
        ValueError: If the dataframe is not calendar-complete or is missing
            required columns.
    """
    _validate_calendar_complete_data(dataframe)

    unique_dates = dataframe[[DATE_COLUMN]].drop_duplicates()
    date_features = add_date_features(unique_dates)
    date_feature_index = date_features.set_index(DATE_COLUMN)
    is_weekend_by_date = date_feature_index["is_weekend"].eq(1)
    is_federal_holiday_weekday_by_date = (
        date_feature_index["is_fed_hol"].eq(1) & ~is_weekend_by_date
    )
    is_working_by_date = ~is_weekend_by_date & ~date_feature_index["is_fed_hol"].eq(1)

    report_source = dataframe[[LOCATION_COLUMN, DATE_COLUMN, IS_MISSING_COLUMN]].copy()
    report_source["_is_working_day"] = report_source[DATE_COLUMN].map(
        is_working_by_date
    )
    report_source["_is_weekend"] = report_source[DATE_COLUMN].map(is_weekend_by_date)
    report_source["_is_federal_holiday_weekday"] = report_source[DATE_COLUMN].map(
        is_federal_holiday_weekday_by_date
    )
    report_source["_is_missing"] = report_source[IS_MISSING_COLUMN].eq(1)
    report_source["_imputed_working_day"] = (
        report_source["_is_missing"] & report_source["_is_working_day"]
    )
    report_source["_imputed_non_working_day"] = (
        report_source["_is_missing"] & ~report_source["_is_working_day"]
    )
    report_source["_imputed_weekend_day"] = (
        report_source["_is_missing"] & report_source["_is_weekend"]
    )
    report_source["_imputed_federal_holiday_weekday"] = (
        report_source["_is_missing"] & report_source["_is_federal_holiday_weekday"]
    )

    total_days = len(date_features)
    total_working_days = int(is_working_by_date.sum())
    total_non_working_days = total_days - total_working_days
    total_weekend_days = int(is_weekend_by_date.sum())
    total_federal_holiday_weekdays = int(is_federal_holiday_weekday_by_date.sum())

    report = (
        report_source.groupby(LOCATION_COLUMN, as_index=False)
        .agg(
            imputed_days=("_is_missing", "sum"),
            imputed_working_days=("_imputed_working_day", "sum"),
            imputed_non_working_days=("_imputed_non_working_day", "sum"),
            imputed_weekend_days=("_imputed_weekend_day", "sum"),
            imputed_federal_holiday_weekdays=(
                "_imputed_federal_holiday_weekday",
                "sum",
            ),
        )
        .sort_values(LOCATION_COLUMN, ignore_index=True)
    )
    report.insert(1, "total_days", total_days)
    report.insert(2, "total_working_days", total_working_days)
    report.insert(3, "total_non_working_days", total_non_working_days)
    report.insert(4, "total_weekend_days", total_weekend_days)
    report.insert(
        5,
        "total_federal_holiday_weekdays",
        total_federal_holiday_weekdays,
    )
    report["imputed_pct_total_days"] = 100 * report["imputed_days"] / total_days
    report["imputed_pct_working_days"] = (
        100 * report["imputed_working_days"] / total_working_days
    )
    report["imputed_pct_non_working_days"] = (
        100 * report["imputed_non_working_days"] / total_non_working_days
    )
    report["imputed_pct_weekend_days"] = (
        100 * report["imputed_weekend_days"] / total_weekend_days
    )
    report["imputed_pct_federal_holiday_weekdays"] = (
        100
        * report["imputed_federal_holiday_weekdays"]
        / total_federal_holiday_weekdays
    )

    return report


def _validate_calendar_complete_data(dataframe: pd.DataFrame) -> None:
    """Ensure each terminal has exactly one row for every date."""
    required_columns = {DATE_COLUMN, LOCATION_COLUMN, IS_MISSING_COLUMN}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            "Cannot create imputation report. Missing required columns: "
            f"{sorted(missing_columns)}."
        )
    if dataframe.empty:
        raise ValueError("Cannot create an imputation report for an empty dataframe.")

    duplicate_rows = dataframe.duplicated([DATE_COLUMN, LOCATION_COLUMN], keep=False)
    if duplicate_rows.any():
        raise ValueError(
            "Cannot create an imputation report because duplicate date-terminal "
            "rows exist."
        )

    invalid_flags = ~dataframe[IS_MISSING_COLUMN].isin([0, 1])
    if invalid_flags.any():
        examples = dataframe.loc[invalid_flags, IS_MISSING_COLUMN].head(5).tolist()
        raise ValueError(
            f"Column '{IS_MISSING_COLUMN}' must contain only 0 or 1. "
            f"Invalid examples: {examples}."
        )

    expected_days = dataframe[DATE_COLUMN].nunique()
    terminal_day_counts = dataframe.groupby(LOCATION_COLUMN)[DATE_COLUMN].nunique()
    incomplete_terminals = terminal_day_counts[terminal_day_counts.ne(expected_days)]
    if not incomplete_terminals.empty:
        raise ValueError(
            "Input is not calendar-complete. Run complete_terminal_calendar first. "
            f"Terminal day counts: {incomplete_terminals.to_dict()}."
        )
