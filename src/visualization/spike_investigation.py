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
            f"Location {terminal}: a second 'peak' sits far out at exactly {spike_value}"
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
            f"Location {terminal}: the {spike_value}-unit volume appears only "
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
            f"Location {terminal}: post-{regime_start.date()} — a near-weekly "
            f"Monday volume of {spike_value}"
        ),
        subtitle=True,
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily volume")
    ax.set_ylim(bottom=0)
    style_legend(ax, ncol=1, loc="lower right")
    fig.tight_layout()
    plt.show()


def _filter_terminal_observations(
    dataframe: pd.DataFrame,
    terminal: str | int,
    holiday_mask: pd.Series | None = None,
    day_type: str = "weekday",
) -> pd.DataFrame:
    """Observed rows for one terminal, filtered by day type and holidays."""
    if day_type not in {"weekday", "weekend", "all"}:
        raise ValueError("day_type must be 'weekday', 'weekend', or 'all'.")

    mask = dataframe["location"].astype(str).eq(str(terminal)) & dataframe[
        "is_missing"
    ].eq(0)
    if day_type == "weekday":
        mask &= dataframe["is_weekend"].eq(0)
    elif day_type == "weekend":
        mask &= dataframe["is_weekend"].eq(1)

    if holiday_mask is not None:
        mask &= ~holiday_mask.reindex(dataframe.index, fill_value=False)
    return dataframe.loc[mask].sort_values("date").copy()


def _resolve_terminals(
    dataframe: pd.DataFrame,
    terminal: str | int | list[str | int],
) -> list[str]:
    """Resolve ``terminal`` to a sorted list of location IDs as strings."""

    def terminal_sort_key(value: str):
        return (0, int(value)) if value.isdigit() else (1, value)

    if isinstance(terminal, str) and terminal.lower() == "all":
        return sorted(dataframe["location"].astype(str).unique(), key=terminal_sort_key)

    if isinstance(terminal, (list, tuple, set)):
        requested = {str(item) for item in terminal}
    else:
        requested = {str(terminal)}

    available = set(dataframe["location"].astype(str))
    missing = requested.difference(available)
    if missing:
        raise ValueError(f"No data found for terminal(s): {sorted(missing)}.")
    return sorted(requested, key=terminal_sort_key)


def plot_baseline_before_after(
    dataframe: pd.DataFrame,
    terminal: str | int | list[str | int] = "5",
    spike_value: float | bool = 90,
    regime_start: str | pd.Timestamp = "2025-03-31",
    holiday_mask: pd.Series | None = None,
    day_type: str = "weekday",
    rolling_window: int = 60,
) -> pd.DataFrame:
    """Compare volume distribution and level before/after a regime onset.

    Draws one two-panel figure per requested terminal. When ``spike_value`` is a
    number, that exact volume is dropped before analysis; when it is ``False``,
    every observed volume is kept.

    Args:
        dataframe: Data with ``date``, ``location``, ``actual``, ``is_missing``,
            and ``is_weekend``.
        terminal: One terminal ID, a list of IDs, or ``"all"``.
        spike_value: Exact volume to exclude, or ``False`` to keep all volumes.
        regime_start: Inclusive start of the "after" regime.
        holiday_mask: Optional boolean mask of holiday rows to drop.
        day_type: ``"weekday"``, ``"weekend"``, or ``"all"``.
        rolling_window: Calendar-day window for the rolling mean on the
            right-hand panel.

    Returns:
        A before/after ``describe()`` summary. For multiple terminals the
        result is stacked with a ``location`` index level.

    Raises:
        ValueError: If ``day_type`` / ``rolling_window`` are invalid, a
            requested terminal is missing, or no rows remain after filters.
    """
    apply_visualization_style()

    if day_type not in {"weekday", "weekend", "all"}:
        raise ValueError("day_type must be 'weekday', 'weekend', or 'all'.")
    if not isinstance(rolling_window, int) or rolling_window < 1:
        raise ValueError("rolling_window must be a positive integer.")

    regime_start = pd.Timestamp(regime_start)
    terminals = _resolve_terminals(dataframe, terminal)
    day_type_label = {
        "weekday": "weekdays",
        "weekend": "weekends",
        "all": "all days",
    }[day_type]

    summaries: list[pd.DataFrame] = []
    for terminal_id in terminals:
        base = _filter_terminal_observations(
            dataframe, terminal_id, holiday_mask, day_type=day_type
        )
        if spike_value is not False:
            base = base.loc[base["actual"].ne(spike_value)]

        if base.empty:
            raise ValueError(
                f"No rows remain for location {terminal_id!r} after applying "
                "the filters."
            )

        before = base.loc[base["date"].lt(regime_start), "actual"]
        after = base.loc[base["date"].ge(regime_start), "actual"]
        if before.empty or after.empty:
            raise ValueError(
                f"Location {terminal_id!r} needs observations both before and "
                f"after {regime_start.date()} under the current filters."
            )

        spike_label = f" (excl. {spike_value})" if spike_value is not False else ""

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
                f"Location {terminal_id}: {day_type_label}{spike_label} — "
                f"before vs after {regime_start.date()}"
            ),
            subtitle=True,
        )
        ax1.set_xlabel("Daily volume")
        ax1.set_ylabel("Density")
        style_legend(ax1, prop=body_fontproperties(size=8))

        min_periods = min(10, rolling_window)
        rolling_mean = (
            base.set_index("date")["actual"]
            .rolling(f"{rolling_window}D", min_periods=min_periods)
            .mean()
        )
        ax2.plot(
            base["date"], base["actual"], color=VIZ_COLORS["muted"], lw=0.7, zorder=1
        )
        ax2.plot(
            rolling_mean.index,
            rolling_mean.values,
            color=VIZ_COLORS["text"],
            lw=2,
            zorder=2,
            label=f"{rolling_window}-day rolling mean",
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
            title=(
                f"Location {terminal_id}: {day_type_label} level{spike_label} over time"
            ),
            subtitle=True,
        )
        ax2.set_xlabel("Date")
        ax2.set_ylabel("Daily volume")
        ax2.set_ylim(bottom=0)
        style_legend(ax2, prop=body_fontproperties(size=8))

        fig.tight_layout()
        plt.show()

        summaries.append(
            pd.concat(
                [before.describe().rename("before"), after.describe().rename("after")],
                axis=1,
            )
        )

    if len(summaries) == 1:
        return summaries[0]
    return pd.concat(summaries, keys=terminals, names=["location"])
