"""Plotly figures for the standalone monitoring experience."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

NAVY = "#080C16"
PANEL = "#101827"
CYAN = "#42DCE8"
TEAL = "#1E8D98"
MUTED = "#9AAABC"
WHITE = "#F2F6FA"
AMBER = "#F2B84B"
RED = "#F27878"
GREEN = "#65D6AD"
GRID = "#203044"


def _style(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=24, r=24, t=52, b=24),
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font=dict(family="Consolas, 'Courier New', monospace", color=WHITE, size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color=MUTED),
        ),
        hoverlabel=dict(bgcolor=NAVY, font_color=WHITE),
        coloraxis_colorbar=dict(title="Risk", tickformat=".0%"),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def risk_grid_figure(
    latest: pd.DataFrame,
    selected_atm: str,
    threshold: float,
) -> go.Figure:
    """Create a selectable fleet grid with text and shape redundancy."""

    frame = latest.sort_values("atm_id").reset_index(drop=True).copy()
    frame["column"] = frame.index % 10 + 1
    frame["row"] = frame.index // 10 + 1
    frame["alert"] = frame["risk_probability"] >= threshold
    frame["status"] = frame.apply(
        lambda row: ("ALERT · " if row["alert"] else "WATCH · ") + row["risk_band"],
        axis=1,
    )
    frame["selected"] = frame["atm_id"] == selected_atm
    fig = go.Figure()
    for selected in [False, True]:
        subset = frame[frame["selected"] == selected]
        if subset.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=subset["column"],
                y=subset["row"],
                mode="markers+text",
                name="Selected ATM" if selected else "Fleet ATM",
                customdata=subset[["atm_id", "risk_probability", "status"]],
                text=subset["risk_band"].str[0],
                textposition="middle center",
                textfont=dict(size=10, color=NAVY),
                marker=dict(
                    size=32 if selected else 27,
                    symbol="square",
                    color=subset["risk_probability"],
                    cmin=0,
                    cmax=1,
                    colorscale=[
                        [0.0, "#17444C"],
                        [0.33, "#1E8D98"],
                        [0.66, "#42DCE8"],
                        [0.85, "#F2B84B"],
                        [1.0, "#F27878"],
                    ],
                    showscale=not selected,
                    colorbar=dict(title="Risk", tickformat=".0%") if not selected else None,
                    line=dict(
                        color=WHITE if selected else NAVY,
                        width=3 if selected else 1,
                    ),
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>Risk: %{customdata[1]:.1%}"
                    "<br>%{customdata[2]}<extra></extra>"
                ),
            )
        )
    fig.update_yaxes(
        autorange="reversed",
        title="Fleet row",
        tickmode="linear",
        dtick=1,
    )
    fig.update_xaxes(title="Fleet column", tickmode="linear", dtick=1)
    fig.update_layout(dragmode="select", selectdirection="any")
    return _style(fig, height=max(330, 46 * int(frame["row"].max()) + 120))


def sensor_trace_figure(
    telemetry: pd.DataFrame,
    scored: pd.DataFrame,
    atm_id: str,
    threshold: float,
) -> go.Figure:
    """Link one ATM's raw telemetry, maintenance truth and model alerts."""

    raw = telemetry[telemetry["atm_id"] == atm_id].sort_values("date")
    predictions = scored[scored["atm_id"] == atm_id].sort_values("date")
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.055,
        row_heights=[0.24, 0.24, 0.20, 0.32],
        subplot_titles=(
            "Temperature · °C",
            "Vibration · mm/s",
            "Errors · count/day",
            "Seven-day failure risk · probability",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=raw["date"],
            y=raw["temperature_c"],
            name="Temperature",
            line=dict(color=CYAN, width=1.8),
            connectgaps=False,
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.1f} °C<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=raw["date"],
            y=raw["vibration_mm_s"],
            name="Vibration",
            line=dict(color=GREEN, width=1.8),
            connectgaps=False,
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f} mm/s<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=raw["date"],
            y=raw["error_count"],
            name="Error count",
            marker_color=TEAL,
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.0f} errors<extra></extra>",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=predictions["date"],
            y=predictions["risk_probability"],
            name="Model risk",
            line=dict(color=CYAN, width=2.2),
            hovertemplate="%{x|%Y-%m-%d}<br>Risk %{y:.1%}<extra></extra>",
        ),
        row=4,
        col=1,
    )
    alert_rows = predictions[predictions["risk_probability"] >= threshold]
    fig.add_trace(
        go.Scatter(
            x=alert_rows["date"],
            y=alert_rows["risk_probability"],
            mode="markers",
            name="Alert A days",
            marker=dict(color=AMBER, symbol="triangle-up", size=9),
            hovertemplate="%{x|%Y-%m-%d}<br>Alert · %{y:.1%}<extra></extra>",
        ),
        row=4,
        col=1,
    )
    failures = raw[raw["failure"]]
    fig.add_trace(
        go.Scatter(
            x=failures["date"],
            y=[1.04] * len(failures),
            mode="markers",
            name="Observed failure",
            marker=dict(color=RED, symbol="diamond", size=11),
            hovertemplate="%{x|%Y-%m-%d}<br>Observed failure<extra></extra>",
        ),
        row=4,
        col=1,
    )
    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color=AMBER,
        annotation_text=f"Alert A {threshold:.0%}",
        annotation_font_color=AMBER,
        row=4,
        col=1,
    )
    for service_date in raw.loc[raw["service_event"], "date"]:
        fig.add_vline(
            x=service_date.timestamp() * 1000,
            line_dash="dot",
            line_color=MUTED,
            line_width=1,
        )
    fig.update_yaxes(range=[0, 1.1], tickformat=".0%", row=4, col=1)
    fig.update_yaxes(tickformat=".0f", row=3, col=1)
    return _style(fig, height=650)


def comparison_figure(metrics: pd.DataFrame) -> go.Figure:
    """Show the three decision metrics without mixing their units."""

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Event recall · %", "Median warning · days", "False alarms · /100 days"),
        horizontal_spacing=0.10,
    )
    colors = [CYAN, GREEN, MUTED]
    for column, field, scale in [
        (1, "event_recall", 100),
        (2, "median_advance_warning_days", 1),
        (3, "false_alarms_per_100_operational_days", 1),
    ]:
        fig.add_trace(
            go.Bar(
                x=metrics["rule"],
                y=metrics[field] * scale,
                marker=dict(
                    color=colors,
                    pattern_shape=["", "/", "\\"],
                ),
                text=(metrics[field] * scale).map(lambda value: f"{value:.1f}"),
                textposition="outside",
                hovertemplate="%{x}<br>%{y:.2f}<extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=column,
        )
    fig.update_yaxes(range=[0, 115], row=1, col=1)
    fig.update_xaxes(tickangle=-18)
    return _style(fig, height=390)


def distribution_figure(telemetry: pd.DataFrame) -> go.Figure:
    """Inspect the temperature distribution and missing values separately."""

    fig = go.Figure(
        go.Histogram(
            x=telemetry["temperature_c"],
            nbinsx=32,
            marker_color=TEAL,
            marker_line_color=CYAN,
            marker_line_width=0.4,
            hovertemplate="%{x:.1f} °C<br>%{y} ATM-days<extra></extra>",
        )
    )
    fig.update_xaxes(title="Temperature · °C")
    fig.update_yaxes(title="Observed ATM-days")
    return _style(fig, height=340)
