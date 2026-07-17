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
IS_MISSING_COLUMN = "is_missing"

# Column holding model predictions written back onto the working dataframe.
FORECAST_VOLUME_COLUMN = "forecast_volume"

# Fixed final test window (inclusive on both ends). Held out from every fold.
TEST_START = "2026-03-08"
TEST_END = "2026-04-04"

# Genuine future forecast horizon (inclusive on both ends). No observed data
# exists for this window; the model forecasts it using all available history.
FORECAST_START = "2026-04-05"
FORECAST_END = "2026-05-30"

# Default rolling-validation window length, expressed in weeks.
DEFAULT_VALIDATION_WEEKS = 4

# Seasonal period for weekly patterns: a value one week (seven days) earlier is
# the same weekday. Used by both imputation and the seasonal-naive model.
SEASONAL_PERIOD_DAYS = 7

# Keep the expected header order explicit so input schema changes are caught early.
EXPECTED_COLUMNS = (
    DATE_COLUMN,
    LOCATION_COLUMN,
    ACTUAL_VOLUME_COLUMN,
)

# Python strptime format used by the source dataset, for example: 2021-01-03.
DATE_FORMAT = "%Y-%m-%d"
