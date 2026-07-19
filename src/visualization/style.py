"""Shared matplotlib / plotly styling driven by ``src.config``."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

from ..config import (
    VIZ_BODY_FONT_FAMILY,
    VIZ_COLORS,
    VIZ_FIGSIZE_STANDARD,
    VIZ_FONT_SIZE_ANNOTATION,
    VIZ_FONT_SIZE_AXIS_TITLE,
    VIZ_FONT_SIZE_LEGEND,
    VIZ_FONT_SIZE_SUBTITLE,
    VIZ_FONT_SIZE_TICK,
    VIZ_FONT_SIZE_TITLE,
    VIZ_FONTS_DIR,
    VIZ_PALETTE,
    VIZ_TITLE_FONT_FAMILY,
)

_STYLE_APPLIED = False


def color(name: str) -> str:
    """Return a named palette color from ``VIZ_COLORS``.

    Args:
        name: Key in ``VIZ_COLORS`` (e.g. ``"primary"``, ``"alert"``).

    Returns:
        Hex color string.

    Raises:
        KeyError: If ``name`` is not a defined color role.
    """
    return VIZ_COLORS[name]


def palette(n: int | None = None) -> list[str]:
    """Return the ordered categorical palette, optionally truncated or cycled.

    Args:
        n: If given, return exactly ``n`` colors by cycling ``VIZ_PALETTE``.

    Returns:
        A list of hex color strings.
    """
    base = list(VIZ_PALETTE)
    if n is None:
        return base
    if n <= 0:
        return []
    return [base[i % len(base)] for i in range(n)]


def register_project_fonts(fonts_dir: Path | None = None) -> None:
    """Register TTF/OTF faces from the project fonts directory with matplotlib."""
    directory = Path(fonts_dir) if fonts_dir is not None else VIZ_FONTS_DIR
    if not directory.is_dir():
        return
    for font_path in directory.glob("*.ttf"):
        try:
            font_manager.fontManager.addfont(str(font_path))
        except (OSError, RuntimeError, ValueError):
            continue
    for font_path in directory.glob("*.otf"):
        try:
            font_manager.fontManager.addfont(str(font_path))
        except (OSError, RuntimeError, ValueError):
            continue


def apply_visualization_style(*, force: bool = False) -> None:
    """Apply the project-wide matplotlib rcParams (idempotent).

    Registers local font files, then sets title/body families and sizes from
    ``src.config``. Safe to call repeatedly; use ``force=True`` after editing
    config values in an interactive session.
    """
    global _STYLE_APPLIED
    if _STYLE_APPLIED and not force:
        return

    register_project_fonts()

    # Prefer configured families; fall back to DejaVu if a face is unavailable.
    available = {font.name for font in font_manager.fontManager.ttflist}
    title_family = (
        VIZ_TITLE_FONT_FAMILY
        if VIZ_TITLE_FONT_FAMILY in available
        else "DejaVu Serif"
    )
    body_family = (
        VIZ_BODY_FONT_FAMILY if VIZ_BODY_FONT_FAMILY in available else "DejaVu Sans"
    )

    mpl.rcParams.update(
        {
            "font.family": body_family,
            "font.size": VIZ_FONT_SIZE_TICK,
            "axes.titlesize": VIZ_FONT_SIZE_SUBTITLE,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.labelsize": VIZ_FONT_SIZE_AXIS_TITLE,
            "axes.labelcolor": VIZ_COLORS["text"],
            "axes.edgecolor": VIZ_COLORS["spine"],
            "axes.facecolor": VIZ_COLORS["background"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": VIZ_FONT_SIZE_TICK,
            "ytick.labelsize": VIZ_FONT_SIZE_TICK,
            "xtick.color": VIZ_COLORS["text"],
            "ytick.color": VIZ_COLORS["text"],
            "legend.fontsize": VIZ_FONT_SIZE_LEGEND,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "figure.titlesize": VIZ_FONT_SIZE_TITLE,
            "figure.titleweight": "semibold",
            "text.color": VIZ_COLORS["text"],
            "grid.color": VIZ_COLORS["grid"],
            "grid.linewidth": 0.8,
            "axes.prop_cycle": mpl.cycler(color=list(VIZ_PALETTE)),
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
        }
    )
    # Title face is applied per-artist via ``style_title``; keep body as default.
    mpl.rcParams["font.sans-serif"] = [body_family, "DejaVu Sans"]
    mpl.rcParams["font.serif"] = [title_family, "DejaVu Serif"]
    _STYLE_APPLIED = True


def title_fontproperties(**overrides):
    """FontProperties for chart / subplot titles (display serif)."""
    props = {
        "family": VIZ_TITLE_FONT_FAMILY,
        "size": VIZ_FONT_SIZE_TITLE,
        "weight": "semibold",
    }
    props.update(overrides)
    return font_manager.FontProperties(**props)


def body_fontproperties(**overrides):
    """FontProperties for axis labels, ticks, legend, and annotations."""
    props = {
        "family": VIZ_BODY_FONT_FAMILY,
        "size": VIZ_FONT_SIZE_TICK,
    }
    props.update(overrides)
    return font_manager.FontProperties(**props)


def style_axes(ax, *, title: str | None = None, subtitle: bool = False) -> None:
    """Apply shared spine / face / title styling to a matplotlib Axes.

    Args:
        ax: Target axes.
        title: Optional title text.
        subtitle: If True, use the subplot title size instead of the main title size.
    """
    apply_visualization_style()
    ax.set_facecolor(VIZ_COLORS["background"])
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(VIZ_COLORS["spine"])

    ax.tick_params(colors=VIZ_COLORS["text"], labelsize=VIZ_FONT_SIZE_TICK)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(body_fontproperties(size=VIZ_FONT_SIZE_TICK))

    ax.xaxis.label.set_fontproperties(
        body_fontproperties(size=VIZ_FONT_SIZE_AXIS_TITLE)
    )
    ax.yaxis.label.set_fontproperties(
        body_fontproperties(size=VIZ_FONT_SIZE_AXIS_TITLE)
    )
    ax.xaxis.label.set_color(VIZ_COLORS["text"])
    ax.yaxis.label.set_color(VIZ_COLORS["text"])

    if title is not None:
        size = VIZ_FONT_SIZE_SUBTITLE if subtitle else VIZ_FONT_SIZE_TITLE
        ax.set_title(
            title,
            loc="left",
            pad=12,
            fontproperties=title_fontproperties(size=size),
            color=VIZ_COLORS["text"],
        )


def style_figure_title(fig, title: str, *, x: float = 0.01) -> None:
    """Set a left-aligned figure-level title using the display serif face."""
    apply_visualization_style()
    fig.suptitle(
        title,
        x=x,
        ha="left",
        fontproperties=title_fontproperties(size=VIZ_FONT_SIZE_TITLE),
        color=VIZ_COLORS["text"],
    )


def style_legend(ax, **legend_kwargs) -> None:
    """Draw a frameless legend with the body font."""
    apply_visualization_style()
    kwargs = {"frameon": False, "prop": body_fontproperties(size=VIZ_FONT_SIZE_LEGEND)}
    kwargs.update(legend_kwargs)
    legend = ax.legend(**kwargs)
    if legend is not None:
        for text in legend.get_texts():
            text.set_fontproperties(body_fontproperties(size=VIZ_FONT_SIZE_LEGEND))


def style_colorbar(colorbar) -> None:
    """Apply body font styling to a colorbar."""
    apply_visualization_style()
    colorbar.ax.tick_params(labelsize=VIZ_FONT_SIZE_TICK)
    for label in colorbar.ax.get_yticklabels():
        label.set_fontproperties(body_fontproperties(size=VIZ_FONT_SIZE_TICK))
    if colorbar.ax.yaxis.label is not None:
        colorbar.ax.yaxis.label.set_fontproperties(
            body_fontproperties(size=VIZ_FONT_SIZE_AXIS_TITLE)
        )


def new_figure(figsize=None, **subplots_kwargs):
    """Create a figure/axes pair after applying the shared style."""
    apply_visualization_style()
    if figsize is None:
        figsize = VIZ_FIGSIZE_STANDARD
    return plt.subplots(figsize=figsize, **subplots_kwargs)


def plotly_layout_fonts() -> dict:
    """Font settings dict for Plotly ``update_layout`` / axis titles."""
    apply_visualization_style()
    return {
        "font": {
            "family": VIZ_BODY_FONT_FAMILY,
            "size": VIZ_FONT_SIZE_TICK,
            "color": VIZ_COLORS["text"],
        },
        "title": {
            "font": {
                "family": VIZ_TITLE_FONT_FAMILY,
                "size": VIZ_FONT_SIZE_TITLE,
                "color": VIZ_COLORS["text"],
            }
        },
        "legend": {
            "font": {
                "family": VIZ_BODY_FONT_FAMILY,
                "size": VIZ_FONT_SIZE_LEGEND,
                "color": VIZ_COLORS["text"],
            }
        },
        "xaxis": {
            "title": {
                "font": {
                    "family": VIZ_BODY_FONT_FAMILY,
                    "size": VIZ_FONT_SIZE_AXIS_TITLE,
                    "color": VIZ_COLORS["text"],
                }
            },
            "tickfont": {
                "family": VIZ_BODY_FONT_FAMILY,
                "size": VIZ_FONT_SIZE_TICK,
                "color": VIZ_COLORS["text"],
            },
        },
        "yaxis": {
            "title": {
                "font": {
                    "family": VIZ_BODY_FONT_FAMILY,
                    "size": VIZ_FONT_SIZE_AXIS_TITLE,
                    "color": VIZ_COLORS["text"],
                }
            },
            "tickfont": {
                "family": VIZ_BODY_FONT_FAMILY,
                "size": VIZ_FONT_SIZE_TICK,
                "color": VIZ_COLORS["text"],
            },
        },
        "paper_bgcolor": "white",
        "plot_bgcolor": VIZ_COLORS["background"],
    }


def annotation_kwargs(**overrides) -> dict:
    """Default kwargs for matplotlib text annotations."""
    apply_visualization_style()
    base = {
        "fontsize": VIZ_FONT_SIZE_ANNOTATION,
        "fontfamily": VIZ_BODY_FONT_FAMILY,
        "color": VIZ_COLORS["text"],
    }
    base.update(overrides)
    return base
