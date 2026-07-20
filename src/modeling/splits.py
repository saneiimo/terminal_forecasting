"""Time-based train/validation splits anchored to the fixed test window."""

from dataclasses import dataclass

import pandas as pd

from ..config import (
    DATE_COLUMN,
    DEFAULT_VALIDATION_WEEKS,
    TEST_END,
    TEST_START,
)

_DAYS_PER_WEEK = 7


@dataclass(frozen=True)
class DataSplit:
    """One train/evaluation split of a time series.

    Attributes:
        label: Human-readable identifier, for example ``"fold_1"`` or
            ``"test"``.
        train: Rows strictly before ``eval_start`` (expanding window).
        evaluation: Rows within ``[eval_start, eval_end]`` inclusive.
        eval_start: First date of the evaluation window.
        eval_end: Last date of the evaluation window (inclusive).
        is_test: True for the held-out final test split.
    """

    label: str
    train: pd.DataFrame
    evaluation: pd.DataFrame
    eval_start: pd.Timestamp
    eval_end: pd.Timestamp
    is_test: bool = False


def _month_bounds(month_start: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return inclusive ``(start, end)`` for the calendar month of ``month_start``."""
    start = pd.Timestamp(month_start).normalize().replace(day=1)
    end = start + pd.offsets.MonthEnd(0)
    return start, end


def _last_complete_month_bounds(max_date: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return inclusive bounds for the last fully observed calendar month.

    If ``max_date`` falls on the last day of its month, that month is complete.
    Otherwise the previous calendar month is treated as the last complete month.
    """
    max_date = pd.Timestamp(max_date).normalize()
    month_end = max_date + pd.offsets.MonthEnd(0)
    if max_date >= month_end:
        return _month_bounds(max_date)
    previous_month_end = max_date.replace(day=1) - pd.Timedelta(days=1)
    return _month_bounds(previous_month_end)


def _build_split(
    data: pd.DataFrame,
    date_column: str,
    label: str,
    eval_start: pd.Timestamp,
    eval_end: pd.Timestamp,
    *,
    is_test: bool = False,
) -> DataSplit:
    """Slice an expanding-window train set and an evaluation window."""
    train = data.loc[data[date_column] < eval_start]
    evaluation = data.loc[
        (data[date_column] >= eval_start) & (data[date_column] <= eval_end)
    ]
    if train.empty:
        raise ValueError(
            f"Split '{label}' starting {eval_start.date()} has no training data."
        )
    return DataSplit(
        label=label,
        train=train,
        evaluation=evaluation,
        eval_start=eval_start,
        eval_end=eval_end,
        is_test=is_test,
    )


def generate_time_based_splits(
    dataframe: pd.DataFrame,
    duration_weeks: int = DEFAULT_VALIDATION_WEEKS,
    step_weeks: int = 1,
    n_splits: int = 3,
    date_column: str = DATE_COLUMN,
    test_start: str | pd.Timestamp = TEST_START,
    test_end: str | pd.Timestamp = TEST_END,
) -> tuple[list[DataSplit], DataSplit]:
    """Build rolling validation folds plus the fixed final test split.

    The most recent validation fold ends the day before ``test_start``. Each
    earlier fold shifts its window back by ``step_weeks``. Every fold uses an
    expanding training window: all rows strictly before the fold's evaluation
    start. The test split trains on all rows before ``test_start`` and
    evaluates on ``[test_start, test_end]``.

    Worked example (``duration_weeks=3``, ``n_splits=3``, ``step_weeks=1``,
    ``test_start=2026-03-09``): validation windows are Feb 2--22, Feb 9--Mar 1,
    and Feb 16--Mar 8.

    Args:
        dataframe: Time-sorted data with a datetime ``date_column``.
        duration_weeks: Length of each validation window in weeks.
        step_weeks: Number of weeks each earlier fold shifts back.
        n_splits: Number of validation folds to generate.
        date_column: Name of the datetime column.
        test_start: First date of the final test window (inclusive).
        test_end: Last date of the final test window (inclusive).

    Returns:
        A tuple ``(validation_folds, test_split)``. ``validation_folds`` is
        ordered chronologically (earliest window first).

    Raises:
        ValueError: If parameters are non-positive or the earliest fold starts
            before the data begins.
    """
    if duration_weeks <= 0 or step_weeks <= 0 or n_splits <= 0:
        raise ValueError(
            "duration_weeks, step_weeks, and n_splits must all be positive."
        )

    data = dataframe.sort_values(date_column).copy()
    test_start_ts = pd.Timestamp(test_start)
    test_end_ts = pd.Timestamp(test_end)

    duration = pd.Timedelta(days=duration_weeks * _DAYS_PER_WEEK)
    step = pd.Timedelta(days=step_weeks * _DAYS_PER_WEEK)
    one_day = pd.Timedelta(days=1)

    # Anchor the most recent fold so its evaluation window ends the day before
    # the test window opens.
    latest_eval_end = test_start_ts - one_day

    folds: list[DataSplit] = []
    for reverse_index in range(n_splits):
        eval_end = latest_eval_end - reverse_index * step
        eval_start = eval_end - duration + one_day
        try:
            folds.append(
                _build_split(
                    data,
                    date_column,
                    label=f"fold_{n_splits - reverse_index}",
                    eval_start=eval_start,
                    eval_end=eval_end,
                )
            )
        except ValueError as exc:
            raise ValueError(
                f"Validation fold starting {eval_start.date()} has no training "
                "data. Reduce n_splits, duration_weeks, or step_weeks."
            ) from exc

    # Order chronologically so fold_1 is the earliest window.
    folds.reverse()

    test_split = _build_split(
        data,
        date_column,
        label="test",
        eval_start=test_start_ts,
        eval_end=test_end_ts,
        is_test=True,
    )

    return folds, test_split


def generate_monthly_splits(
    dataframe: pd.DataFrame,
    n_splits: int = 3,
    date_column: str = DATE_COLUMN,
) -> tuple[list[DataSplit], DataSplit]:
    """Build calendar-month validation folds plus a monthly test split.

    The test window is the last complete calendar month present in
    ``dataframe``. Each validation fold is one prior calendar month: the most
    recent fold is the month immediately before test, and earlier folds walk
    back one month at a time for ``n_splits`` months. Training always uses an
    expanding window (all rows strictly before the evaluation month).

    Worked example (data ending ``2026-04-04``, ``n_splits=3``): test is March
    2026; validation folds are December 2025, January 2026, and February 2026.

    Args:
        dataframe: Time-sorted data with a datetime ``date_column``.
        n_splits: Number of monthly validation folds to generate.
        date_column: Name of the datetime column.

    Returns:
        A tuple ``(validation_folds, test_split)``. ``validation_folds`` is
        ordered chronologically (earliest month first as ``fold_1``).

    Raises:
        ValueError: If ``n_splits`` is non-positive, the dataframe has no
            dates, or the earliest fold has no training data.
    """
    if n_splits <= 0:
        raise ValueError("n_splits must be positive.")

    data = dataframe.sort_values(date_column).copy()
    if data.empty:
        raise ValueError("Cannot build monthly splits from an empty dataframe.")

    test_start, test_end = _last_complete_month_bounds(data[date_column].max())

    folds: list[DataSplit] = []
    for reverse_index in range(n_splits):
        # reverse_index=0 → month immediately before test (most recent fold).
        eval_start = (test_start - pd.DateOffset(months=reverse_index + 1)).normalize()
        eval_start, eval_end = _month_bounds(eval_start)
        try:
            folds.append(
                _build_split(
                    data,
                    date_column,
                    label=f"fold_{n_splits - reverse_index}",
                    eval_start=eval_start,
                    eval_end=eval_end,
                )
            )
        except ValueError as exc:
            raise ValueError(
                f"Validation fold for {eval_start.strftime('%Y-%m')} has no "
                "training data. Reduce n_splits."
            ) from exc

    folds.reverse()

    test_split = _build_split(
        data,
        date_column,
        label="test",
        eval_start=test_start,
        eval_end=test_end,
        is_test=True,
    )

    return folds, test_split
