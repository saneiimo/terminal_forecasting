"""Same-weekday-last-week imputation for calendar-complete terminal data."""

import pandas as pd

from ..config import (
    ACTUAL_VOLUME_COLUMN,
    DATE_COLUMN,
    IS_MISSING_COLUMN,
    LOCATION_COLUMN,
    SEASONAL_PERIOD_DAYS,
)


def impute_same_weekday_last_week(
    dataframe: pd.DataFrame,
    period_days: int = SEASONAL_PERIOD_DAYS,
) -> pd.DataFrame:
    """Impute missing volumes from the same weekday one week earlier.

    Rows flagged ``is_missing == 1`` (zero-filled by
    ``complete_terminal_calendar``) are replaced with the volume observed
    ``period_days`` days earlier for the same terminal. Because the input is a
    complete daily panel, that earlier value is the same weekday of the
    previous week. Imputation is applied from earliest to latest date, so when
    consecutive weeks are missing the gap is filled recursively: a filled value
    can itself seed the following week's imputation.

    The ``is_missing`` flag is left untouched so downstream scoring can still
    distinguish genuinely observed days from imputed ones.

    Args:
        dataframe: Calendar-complete data containing date, location, actual,
            and ``is_missing`` columns.
        period_days: Seasonal lag in days used to source the replacement value.

    Returns:
        A copy of the input with imputed volumes in ``actual``. Missing values
        with no valid same-weekday history remain as their original zero fill.

    Raises:
        ValueError: If required columns are absent from the input.
    """
    required_columns = {
        DATE_COLUMN,
        LOCATION_COLUMN,
        ACTUAL_VOLUME_COLUMN,
        IS_MISSING_COLUMN,
    }
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            "Cannot impute missing volumes. Missing required columns: "
            f"{sorted(missing_columns)}."
        )

    imputed = dataframe.sort_values([LOCATION_COLUMN, DATE_COLUMN]).reset_index(
        drop=True
    )

    # Rebuild the volume column terminal by terminal. Each group's rows are
    # contiguous and date-ordered after the sort above, so a positional shift
    # of ``period_days`` rows equals a same-weekday-last-week lag on the
    # complete daily panel.
    imputed_volumes = imputed[ACTUAL_VOLUME_COLUMN].astype("float64").copy()
    for row_labels in imputed.groupby(LOCATION_COLUMN, sort=False).groups.values():
        terminal_rows = imputed.loc[row_labels]
        # Blank out missing days so they can be sourced from earlier weeks.
        volumes = (
            terminal_rows[ACTUAL_VOLUME_COLUMN]
            .astype("float64")
            .mask(terminal_rows[IS_MISSING_COLUMN].eq(1))
        )

        # Repeatedly copy the value one week earlier forward until no further
        # gaps can be filled. Each pass extends the reach by another week, so
        # runs of consecutive missing weeks resolve in order.
        while True:
            remaining_missing = int(volumes.isna().sum())
            if remaining_missing == 0:
                break
            filled = volumes.fillna(volumes.shift(period_days))
            if int(filled.isna().sum()) == remaining_missing:
                # No progress: remaining gaps have no same-weekday history.
                volumes = filled
                break
            volumes = filled

        imputed_volumes.loc[row_labels] = volumes.fillna(0)

    # Volumes are integer counts; restore the integer dtype after float math.
    imputed[ACTUAL_VOLUME_COLUMN] = imputed_volumes.round().astype("int64")
    return imputed
