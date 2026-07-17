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
        train = data.loc[data[date_column] < eval_start]
        evaluation = data.loc[
            (data[date_column] >= eval_start) & (data[date_column] <= eval_end)
        ]
        if train.empty:
            raise ValueError(
                f"Validation fold starting {eval_start.date()} has no training "
                "data. Reduce n_splits, duration_weeks, or step_weeks."
            )
        folds.append(
            DataSplit(
                label=f"fold_{n_splits - reverse_index}",
                train=train,
                evaluation=evaluation,
                eval_start=eval_start,
                eval_end=eval_end,
            )
        )

    # Order chronologically so fold_1 is the earliest window.
    folds.reverse()

    test_split = DataSplit(
        label="test",
        train=data.loc[data[date_column] < test_start_ts],
        evaluation=data.loc[
            (data[date_column] >= test_start_ts) & (data[date_column] <= test_end_ts)
        ],
        eval_start=test_start_ts,
        eval_end=test_end_ts,
        is_test=True,
    )

    return folds, test_split
