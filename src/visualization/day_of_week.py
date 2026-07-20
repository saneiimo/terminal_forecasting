"""Day-of-week summary heatmaps."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import Normalize

from ..config import VIZ_CMAP_DIVERGING, VIZ_COLORS, VIZ_FONT_SIZE_ANNOTATION
from .style import (
    annotation_kwargs,
    apply_visualization_style,
    body_fontproperties,
    style_axes,
    style_colorbar,
    title_fontproperties,
)

_WEEKDAY_COLUMNS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
# Switch annotation text to white when cell luminance falls below this.
_DARK_CELL_LUMINANCE = 0.45


def plot_day_of_week_heatmap(
    table: pd.DataFrame,
    title: str,
    normalize_by_row: bool = True,
    weekday_columns: list | None = None,
    cmap: str | None = None,
    value_format: str = "{:,.0f}",
) -> None:
    """Heatmap of a day-of-week summary table (rows=location, cols=weekday).

    Locations are drawn with the highest ID at the top and the lowest at the
    bottom. Cell annotations switch to white on dark fills so values stay
    readable at both ends of the diverging colormap.

    Args:
        table: A summary table like ``average_volume`` or
            ``coefficient_of_variation`` from ``summarize_volume_by_day_of_week``.
        title: Plot title.
        normalize_by_row: If True, color intensity encodes each cell's percent
            difference from that *row's own* mean (so color shows a location's
            relative day-of-week pattern, not its absolute volume). If False,
            color intensity uses one shared scale across the whole grid, which
            is appropriate for already-normalized metrics like coefficient of
            variation.
        weekday_columns: Columns to plot, in order. Defaults to Mon–Fri.
        cmap: Matplotlib colormap name. Defaults to ``VIZ_CMAP_DIVERGING``.
        value_format: Format string used for the annotated (raw) cell values.
    """
    apply_visualization_style()
    if weekday_columns is None:
        weekday_columns = list(_WEEKDAY_COLUMNS)
    if cmap is None:
        cmap = VIZ_CMAP_DIVERGING

    # Highest location ID at the top of the heatmap.
    plot_data = table[weekday_columns].iloc[::-1]

    if normalize_by_row:
        row_mean = plot_data.mean(axis=1)
        color_values = plot_data.sub(row_mean, axis=0).div(row_mean, axis=0) * 100
        vmax = color_values.abs().to_numpy().max()
        vmin = -vmax
        colorbar_label = "% difference from that location's own average"
    else:
        color_values = plot_data
        vmin = plot_data.to_numpy().min()
        vmax = plot_data.to_numpy().max()
        colorbar_label = "Value (shared scale)"

    fig, ax = plt.subplots(
        figsize=(1.4 * len(weekday_columns) + 2, 0.55 * len(plot_data) + 1.5)
    )
    image = ax.imshow(color_values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(weekday_columns)))
    ax.set_xticklabels(weekday_columns)
    ax.set_yticks(range(len(plot_data)))
    ax.set_yticklabels([str(location) for location in plot_data.index])
    ax.set_ylabel("Location")

    colormap = plt.get_cmap(cmap)
    normalize = Normalize(vmin=vmin, vmax=vmax)

    for row_index, location in enumerate(plot_data.index):
        for col_index, day in enumerate(weekday_columns):
            cell_color_value = float(color_values.loc[location, day])
            red, green, blue, _alpha = colormap(normalize(cell_color_value))
            # Relative luminance (sRGB) — white text on dark cells.
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            text_color = (
                "white" if luminance < _DARK_CELL_LUMINANCE else VIZ_COLORS["text"]
            )
            ax.text(
                col_index,
                row_index,
                value_format.format(plot_data.loc[location, day]),
                ha="center",
                va="center",
                **annotation_kwargs(
                    fontsize=VIZ_FONT_SIZE_ANNOTATION,
                    color=text_color,
                ),
            )

    style_axes(ax, title=title)
    for spine in ax.spines.values():
        spine.set_visible(False)

    colorbar = fig.colorbar(image, ax=ax, label=colorbar_label, shrink=0.85)
    style_colorbar(colorbar)
    colorbar.set_label(
        colorbar_label,
        fontproperties=body_fontproperties(),
        color=VIZ_COLORS["text"],
    )
    ax.title.set_fontproperties(title_fontproperties())

    fig.tight_layout()
    plt.show()
