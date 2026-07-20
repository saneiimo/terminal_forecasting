"""Visualization functions for terminal forecasting analysis.

Plot helpers live in sibling modules (for example ``fold_wape``,
``forecast_plot``, ``rolling_mean``, ``day_of_week``). Import them directly
from those modules; this package init only applies the shared matplotlib style.
"""

from .style import apply_visualization_style

# Register fonts / rcParams as soon as the package is imported.
apply_visualization_style()
