"""Utilities for loading and validating terminal forecasting data."""

from pathlib import Path

import pandas as pd

from .config import (
    ACTUAL_VOLUME_COLUMN,
    DATA_PATH,
    DATE_COLUMN,
    DATE_FORMAT,
    EXPECTED_COLUMNS,
    LOCATION_COLUMN,
)


def load_forecast_data(file_path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load a forecasting CSV after validating its schema and date values.

    Column headers are matched case-insensitively (and with surrounding
    whitespace stripped); the returned dataframe always has lower-case
    column names regardless of the casing used in the source file.

    Args:
        file_path: Path to the source CSV file.

    Returns:
        The source data with parsed dates, string terminal IDs, and integer volumes.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        ValueError: If the CSV columns or date values do not match configuration.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    dataframe = pd.read_csv(path)
    dataframe.columns = [str(column).strip().lower() for column in dataframe.columns]
    _validate_columns(dataframe.columns.tolist(), path)
    dataframe[DATE_COLUMN] = _parse_dates(dataframe[DATE_COLUMN], path)
    dataframe[LOCATION_COLUMN] = _parse_locations(dataframe[LOCATION_COLUMN], path)
    dataframe[ACTUAL_VOLUME_COLUMN] = _parse_volumes(
        dataframe[ACTUAL_VOLUME_COLUMN], path
    )

    return dataframe


def _validate_columns(actual_columns: list[str], file_path: Path) -> None:
    """Raise a clear error when CSV headers differ from configured headers."""
    if actual_columns == list(EXPECTED_COLUMNS):
        return

    missing = [column for column in EXPECTED_COLUMNS if column not in actual_columns]
    unexpected = [column for column in actual_columns if column not in EXPECTED_COLUMNS]
    raise ValueError(
        f"CSV column mismatch in '{file_path}'. Expected columns in this order: "
        f"{list(EXPECTED_COLUMNS)}. Found: {actual_columns}. "
        f"Missing: {missing or 'none'}; unexpected: {unexpected or 'none'}. "
        "Update src/config.py only if the input schema is intentionally changing."
    )


def _parse_dates(date_values: pd.Series, file_path: Path) -> pd.Series:
    """Parse configured date values and identify rows that use another format."""
    parsed_dates = pd.to_datetime(date_values, format=DATE_FORMAT, errors="coerce")
    invalid_values = date_values[parsed_dates.isna()].drop_duplicates().head(5).tolist()

    if invalid_values:
        raise ValueError(
            f"Invalid values in '{DATE_COLUMN}' in '{file_path}'. Expected date "
            f"format '{DATE_FORMAT}' (for example, 2021-01-03). Invalid examples: "
            f"{invalid_values}. Review the CSV or update DATE_FORMAT in src/config.py "
            "if the format changed intentionally."
        )

    return parsed_dates


def _parse_locations(location_values: pd.Series, file_path: Path) -> pd.Series:
    """Convert terminal identifiers to non-empty strings."""
    locations = location_values.astype("string").str.strip()
    invalid_locations = locations[locations.isna() | locations.eq("")].head(5).tolist()

    if invalid_locations:
        raise ValueError(
            f"Invalid values in '{LOCATION_COLUMN}' in '{file_path}'. Terminal "
            f"identifiers must be non-empty strings. Invalid examples: "
            f"{invalid_locations}."
        )

    return locations.astype(str)


def _parse_volumes(volume_values: pd.Series, file_path: Path) -> pd.Series:
    """Convert comma-formatted source volumes into integers."""
    normalized_volumes = (
        volume_values.astype("string").str.replace(",", "", regex=False).str.strip()
    )
    parsed_volumes = pd.to_numeric(normalized_volumes, errors="coerce")
    invalid_volumes = volume_values[parsed_volumes.isna()].drop_duplicates().head(5).tolist()

    if invalid_volumes:
        raise ValueError(
            f"Invalid values in '{ACTUAL_VOLUME_COLUMN}' in '{file_path}'. Volumes "
            f"must be whole numbers, optionally using thousands separators such as "
            f"'5,993'. Invalid examples: {invalid_volumes}."
        )

    non_integer_values = parsed_volumes[parsed_volumes.mod(1).ne(0)]
    if not non_integer_values.empty:
        raise ValueError(
            f"Invalid values in '{ACTUAL_VOLUME_COLUMN}' in '{file_path}'. Volumes "
            "must be whole numbers."
        )

    return parsed_volumes.astype(int)
