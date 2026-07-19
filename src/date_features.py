"""Calendar feature engineering for terminal forecasting data."""

from datetime import date, timedelta

import holidays
import numpy as np
import pandas as pd

from .config import DATE_COLUMN

_DOW_DUMMY_PREFIX = "is"
_DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


# Also imported in src/reporting/volume_summary.py).
NATIONWIDE_HOLIDAY_NAMES = (
    "New Year's Day",
    "Good Friday",
    "Canada Day",
    "Labour Day",
    "Christmas Day",
)

# Periods used to cyclically encode calendar features so that, for example,
# December and January are one month apart rather than eleven.
_DOW_PERIOD = 7
_WEEK_OF_YEAR_PERIOD = 52
_MONTH_PERIOD = 12

# Number of days considered the "first" or "last" week of a month.
_DAYS_PER_WEEK = 7

# Standard Canada Post codes for all provinces and territories.
PROV_NAME_TO_CODE = {
    "ONTARIO": "ON",
    "QUEBEC": "QC",
    "BRITISH COLUMBIA": "BC",
    "ALBERTA": "AB",
    "MANITOBA": "MB",
    "SASKATCHEWAN": "SK",
    "NOVA SCOTIA": "NS",
    "NEW BRUNSWICK": "NB",
    "NEWFOUNDLAND AND LABRADOR": "NL",
    "PRINCE EDWARD ISLAND": "PE",
    "YUKON": "YT",
    "NORTHWEST TERRITORIES": "NT",
    "NUNAVUT": "NU",
}


def add_date_features(
    dataframe: pd.DataFrame,
    date_column: str = DATE_COLUMN,
) -> pd.DataFrame:
    """Add calendar and Canadian holiday features to each input row.

    Features are calculated only once for each distinct date, then joined back
    to every terminal row. Provincial and territorial holiday flags include
    public holidays that apply in each jurisdiction, including Canada-wide
    holidays. Nationwide holiday flags cover New Year's Day, Good Friday,
    Canada Day, Labour Day, and Christmas Day.

    Added features, in the order they appear in the output:
        day_name: Day-of-week name.
        is_weekend: 1 for Saturday and Sunday.
        is_{DAY}: One-hot encoding of ``day_name`` (for example ``is_Mon``).
        dow: 0 (Mon)--6 (Sun) day-of-week index.
        is_nationwide_hol: 1 for nationwide holidays, including the Monday a
            weekend holiday is shifted to.
        is_shifted_nationwide: 1 only for the Monday a weekend nationwide
            holiday shifted to (a subset of ``is_nationwide_hol``).
        days_to_closest_holiday: Absolute day distance to the nearest
            nationwide holiday (0 if the date itself is one).
        is_first_week_of_month, is_last_week_of_month: 1 if the date falls in
            the first/last 7 days of its month.
        dow_sin, dow_cos: Cyclical encoding of day of week.
        woy_sin, woy_cos: Cyclical encoding of ISO week of year.
        month_sin, month_cos: Cyclical encoding of month of year.
        is_fed_hol: 1 for Canadian federal (government) holidays.
        is_shifted_fed: 1 only for the Monday a weekend federal holiday
            shifted to (a subset of ``is_fed_hol`` -- the ``holidays``
            package already folds this shift into ``is_fed_hol`` itself, so
            this column just isolates that subset).
        is_{PROV}_hol: Provincial/territorial holiday flag for each province.
        is_shifted_prov: 1 if any province's holiday falls on a weekend and
            this date is the following Monday it shifts to. Unlike the
            federal calendar, the ``holidays`` package does not consistently
            auto-shift provincial holidays (for example, Quebec's
            Saint-Jean-Baptiste Day is not shifted even when it falls on a
            Saturday), so this flag is computed explicitly here and is
            **not** already folded into the ``is_{PROV}_hol`` columns above.

    Args:
        dataframe: Data containing a parsed date column, such as the output of
            ``complete_terminal_calendar``.
        date_column: Name of the parsed datetime column.

    Returns:
        The input data with calendar and holiday indicator columns.

    Raises:
        ValueError: If the date column is missing, contains null values, or is not
            a datetime dtype.
    """
    _validate_dates(dataframe, date_column)
    dates = dataframe[[date_column]].drop_duplicates().sort_values(date_column)
    date_features = _build_date_features(dates, date_column)

    # Each feature table row represents one date, but input may contain many terminals.
    return dataframe.merge(
        date_features,
        on=date_column,
        how="left",
        validate="many_to_one",
        sort=False,
    )


def _validate_dates(dataframe: pd.DataFrame, date_column: str) -> None:
    """Validate that date features can be computed without implicit coercion."""
    if date_column not in dataframe.columns:
        raise ValueError(f"Date column '{date_column}' is missing from the dataframe.")
    if dataframe[date_column].isna().any():
        raise ValueError(
            f"Date column '{date_column}' contains null values. Parse or remove "
            "them before creating date features."
        )
    if not pd.api.types.is_datetime64_any_dtype(dataframe[date_column]):
        raise ValueError(
            f"Date column '{date_column}' must use a datetime dtype. "
            "Use load_forecast_data before creating date features."
        )


def _build_date_features(dates: pd.DataFrame, date_column: str) -> pd.DataFrame:
    """Build all requested features for a dataframe containing unique dates."""
    features = dates.copy()
    date_series = features[date_column]
    day_of_week = date_series.dt.dayofweek

    features["day_name"] = day_of_week.map(dict(enumerate(_DAY_NAMES)))
    features["is_weekend"] = day_of_week.isin([5, 6]).astype("int8")

    # Build calendars only for years that exist in the data.
    years = date_series.dt.year.unique().tolist()
    date_values = date_series.dt.date
    federal_calendar = holidays.CA(years=years, categories="government")
    features["is_fed_hol"] = date_values.isin(federal_calendar).astype("int8")
    features["is_shifted_fed"] = date_values.isin(
        _build_federal_shifted_holidays(years)
    ).astype("int8")

    nationwide_holidays, shifted_nationwide_holidays = _build_nationwide_holidays(years)
    features["is_nationwide_hol"] = date_values.isin(nationwide_holidays).astype("int8")
    features["is_shifted_nationwide"] = date_values.isin(
        shifted_nationwide_holidays
    ).astype("int8")
    features["days_to_closest_holiday"] = _days_to_closest_holiday(
        date_series, nationwide_holidays
    )

    for day_number, day_name in enumerate(_DAY_NAMES):
        features[f"{_DOW_DUMMY_PREFIX}_{day_name}"] = day_of_week.eq(day_number).astype(
            "int8"
        )

    province_codes = list(PROV_NAME_TO_CODE.values())
    for province_code in province_codes:
        provincial_calendar = holidays.CA(subdiv=province_code, years=years)
        features[f"is_{province_code}_hol"] = date_values.isin(
            provincial_calendar
        ).astype("int8")

    features["is_shifted_prov"] = date_values.isin(
        _build_provincial_shifted_holidays(years, province_codes)
    ).astype("int8")

    day_of_month = date_series.dt.day
    days_in_month = date_series.dt.days_in_month
    features["is_first_week_of_month"] = day_of_month.le(_DAYS_PER_WEEK).astype("int8")
    features["is_last_week_of_month"] = day_of_month.gt(
        days_in_month - _DAYS_PER_WEEK
    ).astype("int8")

    week_of_year = date_series.dt.isocalendar().week.astype("int64")
    month_of_year = date_series.dt.month
    features["dow_sin"], features["dow_cos"] = _cyclical_encode(
        day_of_week, _DOW_PERIOD
    )
    features["woy_sin"], features["woy_cos"] = _cyclical_encode(
        week_of_year, _WEEK_OF_YEAR_PERIOD
    )
    features["month_sin"], features["month_cos"] = _cyclical_encode(
        month_of_year, _MONTH_PERIOD
    )

    features["dow"] = day_of_week.astype("int8")

    # Reindex explicitly so the output column order matches the docstring,
    # independent of the order features happened to be computed above.
    day_of_week_columns = [f"{_DOW_DUMMY_PREFIX}_{day_name}" for day_name in _DAY_NAMES]
    provincial_holiday_columns = [
        f"is_{province_code}_hol" for province_code in PROV_NAME_TO_CODE.values()
    ]
    column_order = [
        date_column,
        "day_name",
        "is_weekend",
        "is_nationwide_hol",
        "is_shifted_nationwide",
        "days_to_closest_holiday",
        "is_first_week_of_month",
        "is_last_week_of_month",
        "dow_sin",
        "dow_cos",
        "woy_sin",
        "woy_cos",
        "month_sin",
        "month_cos",
        *day_of_week_columns,
        "dow",
        "is_fed_hol",
        "is_shifted_fed",
        *provincial_holiday_columns,
        "is_shifted_prov",
    ]
    return features[column_order]


def _cyclical_encode(values: pd.Series, period: int) -> tuple[pd.Series, pd.Series]:
    """Return sine and cosine cyclical encodings of a periodic integer series.

    Cyclical encoding preserves circular distance across period boundaries
    (for example, day-of-week Sunday and Monday are adjacent, and December and
    January are one month apart), which a plain integer feature cannot
    represent for a model.
    """
    radians = 2 * np.pi * values.astype("float64") / period
    return np.sin(radians), np.cos(radians)


def _shift_weekend_to_monday(holiday_date: date) -> date | None:
    """Return the Monday a Saturday/Sunday ``holiday_date`` is observed on.

    Returns ``None`` if ``holiday_date`` doesn't fall on a weekend, since no
    shift applies. This is the single shift rule shared by the nationwide,
    federal, and provincial shifted-holiday builders below, so "shifted
    holiday" means the same thing everywhere in this module.
    """
    if holiday_date.weekday() < 5:
        return None
    return holiday_date + timedelta(days=7 - holiday_date.weekday())


def get_nationwide_holiday_calendar(years: list[int]) -> dict[date, str]:
    """Return nationwide holiday dates mapped to their holiday name.

    The calendar is generated without automatic date-shifting so the business
    rule is explicit: when a nationwide holiday falls on Saturday or Sunday,
    the following Monday is also included in the mapping under the same
    holiday name, representing the shifted observance. This is the single
    source of truth for nationwide holiday naming, reused by
    ``add_date_features`` and by report utilities (see
    ``src/reporting/volume_summary.py``) that need the holiday name rather
    than just a boolean flag.

    Args:
        years: Calendar years to build holidays for.

    Returns:
        Mapping of ``datetime.date`` to holiday name, one entry per original
        holiday date plus one entry per shifted Monday observance.
    """
    canada_holidays = holidays.CA(years=years, observed=False)
    nationwide_holiday_calendar: dict[date, str] = {}

    for holiday_date, holiday_name in canada_holidays.items():
        if holiday_name not in NATIONWIDE_HOLIDAY_NAMES:
            continue

        nationwide_holiday_calendar[holiday_date] = holiday_name

        shifted_date = _shift_weekend_to_monday(holiday_date)
        if shifted_date is not None:
            nationwide_holiday_calendar[shifted_date] = holiday_name

    return nationwide_holiday_calendar


def _build_nationwide_holidays(
    years: list[int],
) -> tuple[set, set]:
    """Return nationwide holiday dates and their Monday observation dates.

    When a nationwide holiday falls on Saturday or Sunday, the next Monday is
    also treated as a holiday and marked as shifted.
    """
    nationwide_holiday_calendar = get_nationwide_holiday_calendar(years)
    original_holiday_dates = holidays.CA(years=years, observed=False)

    nationwide_holidays = set(nationwide_holiday_calendar)
    shifted_holidays = {
        holiday_date
        for holiday_date in nationwide_holidays
        if holiday_date not in original_holiday_dates
    }

    return nationwide_holidays, shifted_holidays


def _build_federal_shifted_holidays(years: list[int]) -> set:
    """Return dates federal holidays are shifted to when they fall on a weekend.

    The ``holidays`` package's "government" category already folds this
    shift into its default (observed) calendar -- for example, Canada Day
    2023 fell on a Saturday and the package already marks the following
    Monday as "Canada Day (observed)". This function isolates just that
    shifted subset (by diffing against the unobserved calendar) so it can be
    exposed as its own ``is_shifted_fed`` column, using the same
    ``_shift_weekend_to_monday`` rule as the nationwide and provincial
    builders for consistency.

    Args:
        years: Calendar years to build holidays for.

    Returns:
        Set of ``datetime.date`` shifted (Monday) observance dates.
    """
    unobserved_calendar = holidays.CA(
        years=years, categories="government", observed=False
    )
    shifted_holidays = set()
    for holiday_date in unobserved_calendar:
        shifted_date = _shift_weekend_to_monday(holiday_date)
        if shifted_date is not None:
            shifted_holidays.add(shifted_date)
    return shifted_holidays


def _build_provincial_shifted_holidays(
    years: list[int], province_codes: list[str]
) -> set:
    """Return dates any province's holiday is shifted to over a weekend.

    Unlike the federal "government" category, the ``holidays`` package does
    not consistently auto-observe weekend holidays for every province -- for
    example, Quebec's Saint-Jean-Baptiste Day is not shifted to a Monday even
    when it falls on a Saturday. The shift is therefore always computed
    explicitly here (from each province's unobserved calendar) rather than
    relying on the package's per-province observed logic, so the resulting
    flag is not already reflected in the ``is_{PROV}_hol`` columns.

    Args:
        years: Calendar years to build holidays for.
        province_codes: Canada Post province/territory codes to check.

    Returns:
        Set of ``datetime.date`` shifted (Monday) observance dates, pooled
        across every province in ``province_codes`` (a date is included if
        at least one province shifts a holiday to it).
    """
    shifted_holidays = set()
    for province_code in province_codes:
        unobserved_calendar = holidays.CA(
            subdiv=province_code, years=years, observed=False
        )
        for holiday_date in unobserved_calendar:
            shifted_date = _shift_weekend_to_monday(holiday_date)
            if shifted_date is not None:
                shifted_holidays.add(shifted_date)
    return shifted_holidays


def _days_to_closest_holiday(dates: pd.Series, holiday_dates: set) -> pd.Series:
    """Return the absolute day distance from each date to its nearest holiday.

    ``holiday_dates`` should include both original and Monday-shifted
    nationwide holidays so proximity is measured against the days actually
    observed as holidays. A date that is itself a holiday has a distance of
    zero.

    Args:
        dates: Datetime series to measure distances for.
        holiday_dates: Holiday dates to measure distance against.

    Returns:
        Series of non-negative day counts, aligned to ``dates.index``.
    """
    if not holiday_dates:
        return pd.Series(np.nan, index=dates.index)

    holiday_index = np.array(sorted(holiday_dates), dtype="datetime64[D]")
    row_values = dates.values.astype("datetime64[D]")

    # The nearest holiday is either the first holiday at or after the date, or
    # the holiday immediately before it.
    insert_at = np.searchsorted(holiday_index, row_values)
    next_index = np.clip(insert_at, 0, len(holiday_index) - 1)
    previous_index = np.clip(insert_at - 1, 0, len(holiday_index) - 1)

    distance_to_next = np.abs(holiday_index[next_index] - row_values).astype("int64")
    distance_to_previous = np.abs(holiday_index[previous_index] - row_values).astype(
        "int64"
    )

    return pd.Series(
        np.minimum(distance_to_next, distance_to_previous),
        index=dates.index,
        dtype="int32",
    )
