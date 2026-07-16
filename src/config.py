"""Central configuration for the terminal forecasting dataset."""

from pathlib import Path

# Resolve paths from this file so imports work regardless of notebook location.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Path to the local source data file.
DATA_PATH = PROJECT_ROOT / "data.csv"

# These defaults mirror the header row in data.csv.
DATE_COLUMN = "date"
LOCATION_COLUMN = "location"
ACTUAL_VOLUME_COLUMN = "actual"

# Keep the expected header order explicit so input schema changes are caught early.
EXPECTED_COLUMNS = (
    DATE_COLUMN,
    LOCATION_COLUMN,
    ACTUAL_VOLUME_COLUMN,
)

# Python strptime format used by the source dataset, for example: 2021-01-03.
DATE_FORMAT = "%Y-%m-%d"
