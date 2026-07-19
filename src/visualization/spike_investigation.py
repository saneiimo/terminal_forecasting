"""Charts for investigating recurring exact-volume spikes at a terminal."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import VIZ_COLORS, VIZ_FIGSIZE_WIDE
from .style import (
    annotation_kwargs,
    apply_visualization_style,
    body_fontproperties,
    style_axes,
    style_legend,
)


def _filter_terminal_weekdays(
    dataframe: pd.DataFrame,
    terminal: str | int,
    holiday_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """Observed weekday rows for one terminal, optionally excluding holidays."""
    mask = (
        dataframe["location"].astype(str).eq(str(terminal))
        & dataframe["is_missing"].eq(0)
        & dataframe["is_weekend"].eq(0)
    )
    if holiday_mask is not None:
        mask &= ~holiday_mask.reindex(dataframe.index, fill_value=False)
    return dataframe.loc[mask].sort_values("date").copy()


def plot_spike_value_histogram(
    dataframe: pd.DataFrame,
    terminal: str | int = "5",
    spike_value: float = 90,
    holiday_mask: pd.Series | None = None,
    bins: int = 40,
) -> None:
    """Histogram highlighting a recurring exact volume value."""
    apply_visualization_style()
    df = _filter_terminal_weekdays(dataframe, terminal, holiday_mask)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    _counts, bin_edges, patches = ax.hist(
        df["actual"],
        bins=bins,
        color=VIZ_COLORS["muted"],
        edgecolor="white",
    )

    bin_width = bin_edges[1] - bin_edges[0]
    spike_height = 0
    for patch, left_edge in zip(patches, bin_edges[:-1]):
        if left_edge <= spike_value < left_edge + bin_width:
            patch.set_facecolor(VIZ_COLORS["alert"])
            spike_height = patch.get_height()

    n_spike = int(df["actual"].eq(spike_value).sum())
    ax.annotate(
        f"Recurring exact value = {spike_value}\n({n_spike} days)",
        xy=(spike_value, spike_height),
        xytext=(spike_value - 35, spike_height + 5),
        arrowprops={"arrowstyle": "->", "color": VIZ_COLORS["alert"]},
        **annotation_kwargs(color=VIZ_COLORS["alert"], fontweight="bold", fontsize=10),
    )
    ax.axvline(
        df["actual"].mean(),
        color=VIZ_COLORS["text"],
        ls="--",
        lw=1,
        label=f"Mean ≈ {df['actual'].mean():.0f}",
    )
    style_axes(
        ax,
        title=(
            f"Terminal {terminal}: a second 'peak' sits far out at exactly {spike_value}"
        ),
        subtitle=True,
    )
    ax.set_xlabel("Daily volume")
    ax.set_ylabel("Number of days")
    style_legend(ax)
    fig.tight_layout()
    plt.show()


def plot_spike_timeline(
    dataframe: pd.DataFrame,
    terminal: str | int = "5",
    spike_value: float = 90,
    regime_start: str | pd.Timestamp = "2025-03-31",
    holiday_mask: pd.Series | None = None,
) -> None:
    """Full-history timeline with spike days highlighted and regime onset marked."""
    apply_visualization_style()
    regime_start = pd.Timestamp(regime_start)
    df = _filter_terminal_weekdays(dataframe, terminal, holiday_mask)

    fig, ax = plt.subplots(figsize=VIZ_FIGSIZE_WIDE)
    ax.plot(
        df["date"],
        df["actual"],
        color=VIZ_COLORS["muted"],
        lw=0.8,
        zorder=1,
        label="Daily volume",
    )

    spike = df.loc[df["actual"].eq(spike_value)].copy()
    is_monday = pd.to_datetime(spike["date"]).dt.dayofweek.eq(0)

    ax.scatter(
        spike.loc[is_monday, "date"],
        spike.loc[is_monday, "actual"],
        color=VIZ_COLORS["alert"],
        s=32,
        zorder=3,
        label=f"{spike_value} on a Monday",
    )
    ax.scatter(
        spike.loc[~is_monday, "date"],
        spike.loc[~is_monday, "actual"],
        color=VIZ_COLORS["quinary"],
        s=32,
        zorder=3,
        marker="D",
        label=f"{spike_value} on another weekday",
    )

    ax.axvline(
        regime_start,
        color=VIZ_COLORS["tertiary"],
        ls="--",
        lw=1.5,
        label=f"Onset ≈ {regime_start.date()}",
    )
    style_axes(
        ax,
        title=(
            f"Terminal {terminal}: the {spike_value}-unit shipment appears only "
            f"from ~{regime_start.date()}"
        ),
        subtitle=True,
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily volume")
    style_legend(ax, ncol=2)
    fig.tight_layout()
    plt.show()


def plot_spike_post_onset(
    dataframe: pd.DataFrame,
    terminal: str | int = "5",
    spike_value: float = 90,
    regime_start: str | pd.Timestamp = "2025-03-31",
    holiday_mask: pd.Series | None = None,
) -> None:
    """Post-onset zoom with Monday guides and spike markers."""
    apply_visualization_style()
    regime_start = pd.Timestamp(regime_start)
    post = _filter_terminal_weekdays(dataframe, terminal, holiday_mask)
    post = post.loc[post["date"].ge(regime_start)]

    fig, ax = plt.subplots(figsize=(13, 4.2))

    mondays = pd.date_range(post["date"].min(), post["date"].max(), freq="W-MON")
    for monday in mondays:
        ax.axvline(monday, color=VIZ_COLORS["grid"], lw=0.8, zorder=0)

    ax.plot(
        post["date"],
        post["actual"],
        color=VIZ_COLORS["neutral"],
        lw=1.0,
        marker="o",
        markersize=3,
        zorder=2,
        label="Daily volume",
    )

    spike = post.loc[post["actual"].eq(spike_value)].copy()
    is_monday = pd.to_datetime(spike["date"]).dt.dayofweek.eq(0)
    ax.scatter(
        spike.loc[is_monday, "date"],
        spike.loc[is_monday, "actual"],
        color=VIZ_COLORS["alert"],
        s=45,
        zorder=4,
        label=f"{spike_value} on a Monday",
    )
    ax.scatter(
        spike.loc[~is_monday, "date"],
        spike.loc[~is_monday, "actual"],
        color=VIZ_COLORS["quinary"],
        s=45,
        marker="D",
        zorder=4,
        label=f"{spike_value} on another weekday",
    )

    style_axes(
        ax,
        title=(
            f"Terminal {terminal}: post-{regime_start.date()} — a near-weekly "
            f"Monday shipment of {spike_value}"
        ),
        subtitle=True,
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily volume")
    ax.set_ylim(bottom=0)
    style_legend(ax, ncol=1, loc="lower right")
    fig.tight_layout()
    plt.show()


def plot_baseline_before_after(
    dataframe: pd.DataFrame,
    terminal: str | int = "5",
    spike_value: float = 90,
    regime_start: str | pd.Timestamp = "2025-03-31",
    holiday_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """Compare baseline (spike-excluded) distribution and level before/after onset.

    Returns:
        A two-column describe() summary (before / after) for the baseline series.
    """
    apply_visualization_style()
    regime_start = pd.Timestamp(regime_start)
    base = _filter_terminal_weekdays(dataframe, terminal, holiday_mask)
    base = base.loc[base["actual"].ne(spike_value)]

    before = base.loc[base["date"].lt(regime_start), "actual"]
    after = base.loc[base["date"].ge(regime_start), "actual"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))

    bins = np.histogram_bin_edges(base["actual"], bins=40)
    ax1.hist(
        before,
        bins=bins,
        density=True,
        color=VIZ_COLORS["primary"],
        alpha=0.55,
        label=f"Before (n={before.size})",
    )
    ax1.hist(
        after,
        bins=bins,
        density=True,
        color=VIZ_COLORS["alert"],
        alpha=0.55,
        label=f"After (n={after.size})",
    )
    ax1.axvline(
        before.mean(),
        color=VIZ_COLORS["primary"],
        ls="--",
        lw=1.5,
        label=f"Before mean ≈ {before.mean():.1f}",
    )
    ax1.axvline(
        after.mean(),
        color=VIZ_COLORS["alert"],
        ls="--",
        lw=1.5,
        label=f"After mean ≈ {after.mean():.1f}",
    )
    style_axes(
        ax1,
        title=(
            f"Terminal {terminal}: baseline (excl. {spike_value}) — before vs after "
            f"{regime_start.date()}"
        ),
        subtitle=True,
    )
    ax1.set_xlabel("Daily volume")
    ax1.set_ylabel("Density")
    style_legend(ax1, prop=body_fontproperties(size=8))

    rolling_median = (
        base.set_index("date")["actual"].rolling("60D", min_periods=10).median()
    )
    ax2.plot(base["date"], base["actual"], color=VIZ_COLORS["muted"], lw=0.7, zorder=1)
    ax2.plot(
        rolling_median.index,
        rolling_median.values,
        color=VIZ_COLORS["text"],
        lw=2,
        zorder=2,
        label="60-day rolling median",
    )
    ax2.axvline(
        regime_start,
        color=VIZ_COLORS["tertiary"],
        ls="--",
        lw=1.5,
        label=f"Onset {regime_start.date()}",
    )
    style_axes(
        ax2,
        title=f"Terminal {terminal}: baseline level (excl. {spike_value}) over time",
        subtitle=True,
    )
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Daily volume")
    ax2.set_ylim(bottom=0)
    style_legend(ax2, prop=body_fontproperties(size=8))

    fig.tight_layout()
    plt.show()

    summary = pd.concat(
        [before.describe().rename("before"), after.describe().rename("after")],
        axis=1,
    )
    return summary
