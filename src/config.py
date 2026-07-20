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

# Optional prediction-interval bounds written when the pipeline is asked for
# uncertainty and the model supports it.
FORECAST_LOWER_COLUMN = "forecast_lower"
FORECAST_UPPER_COLUMN = "forecast_upper"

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

# ---------------------------------------------------------------------------
# Visualization style (fonts, sizes, palette). Edit here to restyle all charts.
# ---------------------------------------------------------------------------

# Font families. Titles use the display serif; all other chart text uses the
# sans body face. Files under ``assets/fonts`` are registered at runtime.
VIZ_TITLE_FONT_FAMILY = "Cormorant Garamond"
VIZ_BODY_FONT_FAMILY = "Barlow"

# Font sizes in points (matplotlib) / pixels (plotly layout fonts).
VIZ_FONT_SIZE_TITLE = 22
VIZ_FONT_SIZE_SUBTITLE = 19
VIZ_FONT_SIZE_AXIS_TITLE = 16
VIZ_FONT_SIZE_TICK = 11
VIZ_FONT_SIZE_LEGEND = 11
VIZ_FONT_SIZE_ANNOTATION = 10

# Named roles in a shared, low-saturation palette. Prefer these keys over
# hard-coded hex values so every chart stays consistent.
VIZ_COLORS = {
    "primary": "#2F4A6A",  # deep slate blue — main series / bars
    "secondary": "#C47B5B",  # terracotta — secondary series / weekends
    "tertiary": "#5B8A8A",  # muted teal — third series / accents
    "quaternary": "#7A6B8A",  # dusty mauve — fourth category
    "quinary": "#C4A35A",  # warm gold — fifth category / highlights
    "senary": "#6B8F71",  # sage — sixth category / medians
    "alert": "#B85C5C",  # muted red — missing / spikes / warnings
    "neutral": "#6B7280",  # mid gray — baselines / connecting lines
    "muted": "#A8A29E",  # light warm gray — background series
    "grid": "#E5E2DC",  # faint grid / monday guides
    "background": "#FAFAF8",  # figure / axes face
    "text": "#2C2C2C",  # primary text
    "spine": "#B0AFA8",  # axis spines
}

# Ordered categorical palette (cycles for multi-series charts).
VIZ_PALETTE = (
    VIZ_COLORS["primary"],
    VIZ_COLORS["secondary"],
    VIZ_COLORS["tertiary"],
    VIZ_COLORS["quaternary"],
    VIZ_COLORS["quinary"],
    VIZ_COLORS["senary"],
    VIZ_COLORS["alert"],
    VIZ_COLORS["neutral"],
)

# Sequential / diverging colormaps for heatmaps (matplotlib colormap names).
VIZ_CMAP_SEQUENTIAL = "Blues"
VIZ_CMAP_DIVERGING = "RdBu_r"

# Default figure sizes (width, height) in inches.
VIZ_FIGSIZE_WIDE = (13.0, 5.5)
VIZ_FIGSIZE_STANDARD = (11.0, 5.0)
VIZ_FIGSIZE_TALL = (10.0, 7.0)

# Directory holding downloaded TTF/OTF faces for the configured families.
VIZ_FONTS_DIR = PROJECT_ROOT / "assets" / "fonts"
