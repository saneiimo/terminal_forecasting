"""Interactive actual-volume time series, highlighted by holiday type."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ..config import VIZ_COLORS, VIZ_TITLE_FONT_FAMILY
from .style import apply_visualization_style, plotly_layout_fonts


def plot_terminal_actuals_over_time(
    dataframe: pd.DataFrame,
    terminal_location: str | int = "all",
    day_type: str = "all",
    show_missing: bool = True,
) -> None:
    """Create interactive actual-volume plots with holiday/missingness categories.

    Each date is classified into exactly one holiday category using a
    nationwide > federal > provincial priority order, since most nationwide
    holidays are also federal holidays and some are provincial holidays too:
    a date already counted as "nationwide" is never also shown as "federal
    only" or "provincial only". Each category also includes its shifted
    (Monday) observance -- for example "federal only" is true for both the
    original weekend federal holiday and the Monday it shifts to.

    The legend can show or hide each colored category. A neutral base line
    remains visible and retains hover information for every displayed date.

    Args:
        dataframe: Data containing date, location, actual, is_missing,
            is_weekend, is_fed_hol, is_shifted_fed, is_nationwide_hol,
            is_shifted_nationwide, is_shifted_prov, and provincial holiday
            flag columns (``is_{PROV}_hol``), such as the output of
            ``add_date_features``.
        terminal_location: A terminal ID or "all" to create one figure per terminal.
        day_type: Either "weekday", "weekend", or "all".
        show_missing: If False, exclude rows where ``is_missing == 1``.

    Raises:
        ValueError: If required columns are missing, no provincial holiday
            columns are found, ``day_type`` is invalid, or a requested
            terminal has no matching rows.
    """
    apply_visualization_style()

    required_columns = {
        "date",
        "location",
        "actual",
        "is_missing",
        "is_weekend",
        "is_fed_hol",
        "is_shifted_fed",
        "is_nationwide_hol",
        "is_shifted_nationwide",
        "is_shifted_prov",
    }
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if day_type not in {"weekday", "weekend", "all"}:
        raise ValueError("day_type must be 'weekday', 'weekend', or 'all'.")

    provincial_holiday_columns = [
        column
        for column in dataframe.columns
        if column.startswith("is_")
        and column.endswith("_hol")
        and len(column[3:-4]) == 2
        and column[3:-4].isupper()
    ]
    if not provincial_holiday_columns:
        raise ValueError("No provincial/territorial holiday flag columns were found.")

    plot_data = dataframe.copy()

    if day_type == "weekday":
        plot_data = plot_data.loc[plot_data["is_weekend"].eq(0)]
    elif day_type == "weekend":
        plot_data = plot_data.loc[plot_data["is_weekend"].eq(1)]

    if not show_missing:
        plot_data = plot_data.loc[plot_data["is_missing"].eq(0)]

    plot_data["_weekday_name"] = pd.to_datetime(plot_data["date"]).dt.day_name()
    plot_data["_is_missing"] = plot_data["is_missing"].eq(1)

    # Each flag includes its shifted (Monday) observance.
    plot_data["_is_nationwide_holiday"] = plot_data["is_nationwide_hol"].eq(1) | plot_data[
        "is_shifted_nationwide"
    ].eq(1)
    plot_data["_is_fed_holiday"] = plot_data["is_fed_hol"].eq(1) | plot_data[
        "is_shifted_fed"
    ].eq(1)
    plot_data["_is_provincial_holiday"] = (
        plot_data[provincial_holiday_columns].eq(1).any(axis=1)
        | plot_data["is_shifted_prov"].eq(1)
    )

    # Priority order below (nationwide, then federal, then provincial) makes
    # every date's holiday category mutually exclusive, since most
    # nationwide holidays are also federal (and sometimes provincial too).
    is_federal_only = plot_data["_is_fed_holiday"] & ~plot_data["_is_nationwide_holiday"]
    is_provincial_only = (
        plot_data["_is_provincial_holiday"]
        & ~plot_data["_is_fed_holiday"]
        & ~plot_data["_is_nationwide_holiday"]
    )
    is_nationwide = plot_data["_is_nationwide_holiday"]

    plot_data["_point_type"] = np.select(
        [
            ~plot_data["_is_missing"] & is_federal_only,
            ~plot_data["_is_missing"] & is_provincial_only,
            ~plot_data["_is_missing"] & is_nationwide,
            plot_data["_is_missing"] & ~is_federal_only & ~is_provincial_only & ~is_nationwide,
            plot_data["_is_missing"] & is_federal_only,
            plot_data["_is_missing"] & is_provincial_only,
            plot_data["_is_missing"] & is_nationwide,
        ],
        [
            "Actual — federal only",
            "Actual — provincial only",
            "Actual — nationwide",
            "Missing — neither holiday",
            "Missing — federal only",
            "Missing — provincial only",
            "Missing — nationwide",
        ],
        default="Unclassified",
    )

    # All visible categories use the same circle marker shape.
    point_styles = {
        "Actual — federal only": {"color": VIZ_COLORS["quinary"]},
        "Actual — provincial only": {"color": VIZ_COLORS["tertiary"]},
        "Actual — nationwide": {"color": VIZ_COLORS["quaternary"]},
        "Missing — neither holiday": {"color": VIZ_COLORS["alert"]},
        "Missing — federal only": {"color": VIZ_COLORS["secondary"]},
        "Missing — provincial only": {"color": VIZ_COLORS["senary"]},
        "Missing — nationwide": {"color": VIZ_COLORS["primary"]},
    }

    def terminal_sort_key(value):
        value_as_string = str(value)
        return (
            (0, int(value_as_string))
            if value_as_string.isdigit()
            else (1, value_as_string)
        )

    if str(terminal_location).lower() == "all":
        terminals = sorted(plot_data["location"].unique(), key=terminal_sort_key)
    else:
        terminals = [terminal_location]

    def build_customdata(data: pd.DataFrame) -> pd.DataFrame:
        """Build common hover information for each date."""
        return data[
            [
                "_weekday_name",
                "is_missing",
                "_is_fed_holiday",
                "_is_provincial_holiday",
                "_is_nationwide_holiday",
            ]
        ]

    hover_template = (
        "Date: %{x|%Y-%m-%d}<br>"
        "Weekday: %{customdata[0]}<br>"
        "Actual volume: %{y:,.0f}<br>"
        "Missing source record: %{customdata[1]}<br>"
        "Federal holiday: %{customdata[2]}<br>"
        "Provincial/territorial holiday: %{customdata[3]}<br>"
        "Nationwide holiday: %{customdata[4]}"
        "<extra></extra>"
    )

    for terminal in terminals:
        terminal_data = (
            plot_data.loc[plot_data["location"].astype(str).eq(str(terminal))]
            .sort_values("date")
        )

        if terminal_data.empty:
            raise ValueError(f"No {day_type} data found for terminal {terminal!r}.")

        figure = go.Figure()

        # Neutral line retains hover information for every displayed date.
        figure.add_trace(
            go.Scatter(
                x=terminal_data["date"],
                y=terminal_data["actual"],
                mode="lines",
                name="All displayed observations",
                line={"color": VIZ_COLORS["muted"], "width": 1},
                customdata=build_customdata(terminal_data),
                hovertemplate=hover_template,
                showlegend=False,
            )
        )

        # Actual observations on non-holidays have no highlighted marker.
        # Remaining groups can be shown/hidden through the legend.
        for point_type, style in point_styles.items():
            point_data = terminal_data.loc[
                terminal_data["_point_type"].eq(point_type)
            ]

            if point_data.empty:
                continue

            figure.add_trace(
                go.Scatter(
                    x=point_data["date"],
                    y=point_data["actual"],
                    mode="markers",
                    name=point_type,
                    marker={
                        "color": style["color"],
                        "symbol": "circle",
                        "size": 8,
                        "line": {"color": "white", "width": 0.5},
                    },
                    customdata=build_customdata(point_data),
                    hovertemplate=hover_template,
                )
            )

        missing_label = "including missing rows" if show_missing else "excluding missing rows"
        layout_fonts = plotly_layout_fonts()

        figure.update_layout(
            title={
                "text": (
                    f"Terminal {terminal} — Actual volume "
                    f"({day_type.capitalize()}s, {missing_label})"
                ),
                "x": 0.01,
                "xanchor": "left",
                "font": {
                    "family": VIZ_TITLE_FONT_FAMILY,
                    "size": layout_fonts["title"]["font"]["size"],
                    "color": VIZ_COLORS["text"],
                },
            },
            font=layout_fonts["font"],
            legend={
                **layout_fonts["legend"],
                "orientation": "h",
                "y": 1.15,
                "x": 0,
                "itemclick": "toggle",
                "itemdoubleclick": "toggleothers",
            },
            paper_bgcolor=layout_fonts["paper_bgcolor"],
            plot_bgcolor=layout_fonts["plot_bgcolor"],
            template="plotly_white",
            height=520,
            hovermode="closest",
            margin={"l": 70, "r": 30, "t": 120, "b": 70},
        )

        figure.update_xaxes(
            title={"text": "Date", **layout_fonts["xaxis"]["title"]},
            tickfont=layout_fonts["xaxis"]["tickfont"],
            rangeslider={"visible": True},
            rangeselector={
                "buttons": [
                    {
                        "count": 3,
                        "label": "3M",
                        "step": "month",
                        "stepmode": "backward",
                    },
                    {
                        "count": 6,
                        "label": "6M",
                        "step": "month",
                        "stepmode": "backward",
                    },
                    {
                        "count": 1,
                        "label": "1Y",
                        "step": "year",
                        "stepmode": "backward",
                    },
                    {"step": "all", "label": "All"},
                ]
            },
        )
        figure.update_yaxes(
            title={"text": "Actual volume", **layout_fonts["yaxis"]["title"]},
            tickfont=layout_fonts["yaxis"]["tickfont"],
            rangemode="tozero",
        )

        figure.show()