"""Average volume by holiday-type combination (federal, provincial, nationwide)."""

import pandas as pd

from ..config import ACTUAL_VOLUME_COLUMN, IS_MISSING_COLUMN, LOCATION_COLUMN
from ..date_features import PROV_NAME_TO_CODE
from ._shared import sorted_terminals

# Column names produced by add_date_features that this report depends on.
_REQUIRED_COLUMNS = {
    LOCATION_COLUMN,
    ACTUAL_VOLUME_COLUMN,
    IS_MISSING_COLUMN,
    "is_weekend",
    "is_fed_hol",
    "is_shifted_fed",
    "is_nationwide_hol",
    "is_shifted_nationwide",
    "is_shifted_prov",
}


def summarize_volume_by_holiday_combination(
    dataframe: pd.DataFrame,
    day_type: str = "all",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize non-missing observation counts and average volume by holiday type.

    Each row is first classified as federal, provincial, and/or nationwide
    (a date can be more than one type at once, for example a nationwide
    holiday that is also a federal holiday), each inclusive of its shifted
    (Monday) observance:

    - Federal: ``is_fed_hol`` or ``is_shifted_fed``.
    - Provincial: any ``is_{PROV}_hol`` column, or ``is_shifted_prov``.
    - Nationwide: ``is_nationwide_hol`` or ``is_shifted_nationwide``.

    Unlike ``plot_terminal_actuals_over_time`` (which assigns each date to a
    single, mutually-exclusive category so a chart legend stays readable),
    this report intentionally shows every pairwise and triple overlap of the
    three types side by side, since the point is to see how much each type
    -- and each combination of types -- overlaps with the others.

    A "None" baseline category is also included: rows within
    the selected ``day_type`` that are none of federal, provincial, or
    nationwide (nor any of their shifted observances). Comparing this
    baseline against the holiday categories shows how much holidays actually
    move volume relative to an ordinary day.

    Args:
        dataframe: Data containing location, actual, is_missing, is_weekend,
            federal/provincial/nationwide holiday flags, and their shifted
            counterparts, such as the output of ``add_date_features``.
        day_type: Either "weekday", "weekend", or "all".

    Returns:
        A tuple of (non_missing_count_table, average_actual_table). Both are
        indexed by terminal and have one column per category: "None (not a
        holiday)", "Federal", "Provincial", "Nationwide", "Federal &
        Provincial", "Federal & Nationwide", "Provincial & Nationwide", and
        "Federal & Provincial & Nationwide". Only non-missing rows
        (``is_missing == 0``) are counted/averaged.

    Raises:
        ValueError: If required columns are missing, ``day_type`` is
            invalid, or no data remains after filtering.
    """
    provincial_holiday_columns = [
        f"is_{province_code}_hol" for province_code in PROV_NAME_TO_CODE.values()
    ]
    required_columns = _REQUIRED_COLUMNS | set(provincial_holiday_columns)
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if day_type not in {"weekday", "weekend", "all"}:
        raise ValueError("day_type must be 'weekday', 'weekend', or 'all'.")

    data = dataframe.copy()

    if day_type == "weekday":
        data = data.loc[data["is_weekend"].eq(0)]
    elif day_type == "weekend":
        data = data.loc[data["is_weekend"].eq(1)]

    # Only rows with genuine (non-imputed) volume are meaningful to average.
    data = data.loc[data[IS_MISSING_COLUMN].eq(0)]

    if data.empty:
        raise ValueError("No data remains after applying the day_type/missing filter.")

    is_federal = data["is_fed_hol"].eq(1) | data["is_shifted_fed"].eq(1)
    is_provincial = data[provincial_holiday_columns].eq(1).any(axis=1) | data[
        "is_shifted_prov"
    ].eq(1)
    is_nationwide = data["is_nationwide_hol"].eq(1) | data["is_shifted_nationwide"].eq(
        1
    )
    is_no_holiday = ~is_federal & ~is_provincial & ~is_nationwide

    # Each holiday category is evaluated independently, so a row can (and
    # often will) count toward more than one column -- that overlap is the
    # point. "None" is mutually exclusive from the rest by
    # construction, since it requires all three flags to be false.
    categories = {
        "None": is_no_holiday,
        "Federal": is_federal,
        "Provincial": is_provincial,
        "Nationwide": is_nationwide,
        "Federal & Provincial": is_federal & is_provincial,
        "Federal & Nationwide": is_federal & is_nationwide,
        "Provincial & Nationwide": is_provincial & is_nationwide,
        "Federal & Provincial & Nationwide": is_federal & is_provincial & is_nationwide,
    }

    terminals = sorted_terminals(data[LOCATION_COLUMN])

    non_missing_count_table = (
        pd.DataFrame(
            {
                category_name: data.loc[category_mask]
                .groupby(LOCATION_COLUMN)[ACTUAL_VOLUME_COLUMN]
                .size()
                for category_name, category_mask in categories.items()
            }
        )
        .reindex(index=terminals, columns=list(categories), fill_value=0)
        .rename_axis(index="Terminal", columns="Holiday category")
    )

    average_actual_table = (
        pd.DataFrame(
            {
                category_name: data.loc[category_mask]
                .groupby(LOCATION_COLUMN)[ACTUAL_VOLUME_COLUMN]
                .mean()
                for category_name, category_mask in categories.items()
            }
        )
        .reindex(index=terminals, columns=list(categories))
        .rename_axis(index="Terminal", columns="Holiday category")
    )

    return non_missing_count_table, average_actual_table
