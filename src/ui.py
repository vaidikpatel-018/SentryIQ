"""Shared visual design system, Plotly helpers, and UI components for SentryIQ."""

from __future__ import annotations

from html import escape

import plotly.graph_objects as go
import streamlit as st

# SentryIQ Design System
BG_MAIN = "#090E16"
BG_PANEL = "#121C28"
BG_ELEVATED = "#162231"
BORDER_SUBTLE = "#25303C"
TEXT_PRIMARY = "#E2E8F0"
TEXT_SECONDARY = "#94A3B8"
ACCENT_PRIMARY = "#5EEAD4"
RISK_HIGH = "#FB7185"
RISK_MEDIUM = "#FBBF24"
LEGIT_COLOR = "#34D399"

SHIELD_SVG = (
    '<svg width="28" height="28" viewBox="0 0 28 28" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<path d="M14 2.5L4.5 6.4V13.3C4.5 19.3 8.55 24.65 14 26C19.45 24.65 23.5 19.3 23.5 13.3V6.4L14 2.5Z" '
    f'fill="{BG_ELEVATED}" stroke="{ACCENT_PRIMARY}" stroke-width="1.6" stroke-linejoin="round"/>'
    f'<path d="M10.2 14.1L12.8 16.7L18.1 11.4" stroke="{ACCENT_PRIMARY}" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)


def inject_global_styles() -> None:
    """Inject SentryIQ's restrained financial intelligence CSS."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {BG_MAIN};
            color: {TEXT_PRIMARY};
            overflow-x: hidden;
        }}
        .block-container {{
            padding-top: 3.25rem;
            padding-bottom: 2.5rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 1320px;
        }}
        /* Hide sidebar toggle when using horizontal navigation */
        section[data-testid="stSidebar"] {{
            background-color: {BG_PANEL};
            border-right: 1px solid {BORDER_SUBTLE};
        }}
        /* Header shell */
        .sentry-topbar {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding-bottom: 0.9rem;
            margin-bottom: 1rem;
            border-bottom: 1px solid {BORDER_SUBTLE};
        }}
        .sentry-brand {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }}
        .sentry-title {{
            font-size: 1.35rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {TEXT_PRIMARY};
            line-height: 1.2;
            margin: 0;
        }}
        .sentry-subtitle {{
            font-size: 0.82rem;
            color: {TEXT_SECONDARY};
            margin: 0.1rem 0 0 0;
        }}
        .sentry-status-strip {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem;
        }}
        .status-pill {{
            background-color: {BG_PANEL};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 6px;
            padding: 0.3rem 0.65rem;
            font-size: 0.78rem;
            color: {TEXT_SECONDARY};
            white-space: nowrap;
        }}
        .status-pill strong {{
            color: {TEXT_PRIMARY};
            font-weight: 600;
        }}
        .status-pill .accent {{
            color: {ACCENT_PRIMARY};
            font-weight: 600;
        }}
        /* Segmented horizontal navigation polish */
        div[data-testid="stSegmentedControl"] {{
            margin-bottom: 1.15rem;
        }}
        div[data-testid="stSegmentedControl"] > div {{
            background-color: {BG_PANEL};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 8px;
            padding: 0.2rem;
        }}
        /* Section intro */
        .section-intro {{
            margin-bottom: 1.15rem;
        }}
        .section-heading {{
            font-size: 1.25rem;
            font-weight: 650;
            letter-spacing: -0.015em;
            color: {TEXT_PRIMARY};
            margin: 0 0 0.25rem 0;
        }}
        .section-lead {{
            font-size: 0.9rem;
            color: {TEXT_SECONDARY};
            line-height: 1.45;
            margin: 0;
            max-width: 78ch;
        }}
        /* Responsive KPI grid */
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 0.85rem;
            margin-bottom: 1rem;
        }}
        .kpi-card {{
            background-color: {BG_PANEL};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 8px;
            padding: 0.95rem 1.1rem;
            box-sizing: border-box;
            min-width: 0;
        }}
        .kpi-label {{
            font-size: 0.73rem;
            text-transform: uppercase;
            letter-spacing: 0.055em;
            color: {TEXT_SECONDARY};
            margin-bottom: 0.35rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .kpi-value {{
            font-size: 1.45rem;
            font-weight: 700;
            color: {TEXT_PRIMARY};
            white-space: nowrap;
            line-height: 1.2;
            font-variant-numeric: tabular-nums;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: {TEXT_SECONDARY};
            margin-top: 0.3rem;
            line-height: 1.35;
        }}
        /* Generic panel card */
        .panel-card {{
            background-color: {BG_PANEL};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 8px;
            padding: 1rem 1.2rem;
            margin-bottom: 1rem;
        }}
        .panel-card-accent {{
            border-left: 3px solid {ACCENT_PRIMARY};
        }}
        .panel-title {{
            font-size: 0.95rem;
            font-weight: 650;
            color: {TEXT_PRIMARY};
            margin: 0 0 0.25rem 0;
        }}
        .panel-subtitle {{
            font-size: 0.82rem;
            color: {TEXT_SECONDARY};
            margin: 0 0 0.75rem 0;
        }}
        .metric-inline-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 0.75rem;
            margin-top: 0.65rem;
        }}
        .metric-inline-item {{
            background-color: {BG_MAIN};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 6px;
            padding: 0.65rem 0.85rem;
        }}
        .metric-inline-label {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {TEXT_SECONDARY};
            white-space: nowrap;
        }}
        .metric-inline-val {{
            font-size: 1.18rem;
            font-weight: 700;
            color: {TEXT_PRIMARY};
            margin-top: 0.2rem;
            white-space: nowrap;
            font-variant-numeric: tabular-nums;
        }}
        /* Chart heading outside Plotly */
        .chart-heading {{
            margin: 0.5rem 0 0.35rem 0;
        }}
        .chart-title {{
            font-size: 0.98rem;
            font-weight: 650;
            color: {TEXT_PRIMARY};
            margin: 0;
        }}
        .chart-caption {{
            font-size: 0.8rem;
            color: {TEXT_SECONDARY};
            margin: 0.12rem 0 0 0;
        }}
        /* Risk badges */
        .risk-badge {{
            display: inline-block;
            padding: 0.25rem 0.65rem;
            border-radius: 5px;
            font-size: 0.84rem;
            font-weight: 650;
            letter-spacing: 0.02em;
            white-space: nowrap;
        }}
        .risk-low {{
            background-color: rgba(52, 211, 153, 0.12);
            color: {LEGIT_COLOR};
            border: 1px solid rgba(52, 211, 153, 0.35);
        }}
        .risk-medium {{
            background-color: rgba(251, 191, 36, 0.12);
            color: {RISK_MEDIUM};
            border: 1px solid rgba(251, 191, 36, 0.35);
        }}
        .risk-high {{
            background-color: rgba(251, 113, 133, 0.14);
            color: {RISK_HIGH};
            border: 1px solid rgba(251, 113, 133, 0.38);
        }}
        /* Score gauge bar */
        .score-bar-wrap {{
            background-color: {BG_MAIN};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 6px;
            padding: 0.8rem 1rem;
            margin-top: 0.75rem;
        }}
        .score-bar-track {{
            position: relative;
            height: 10px;
            background-color: #1B2735;
            border-radius: 999px;
            margin: 0.55rem 0 0.45rem 0;
            overflow: visible;
        }}
        .score-bar-fill {{
            height: 100%;
            border-radius: 999px;
        }}
        .score-bar-threshold {{
            position: absolute;
            top: -4px;
            width: 2px;
            height: 18px;
            background-color: {TEXT_PRIMARY};
        }}
        .score-bar-labels {{
            display: flex;
            justify-content: space-between;
            font-size: 0.75rem;
            color: {TEXT_SECONDARY};
            font-variant-numeric: tabular-nums;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(model_name: str, threshold: float, feature_count: int) -> None:
    """Render the compact SentryIQ brand header and active pipeline strip."""
    st.markdown(
        f"""
        <div class="sentry-topbar">
            <div class="sentry-brand">
                {SHIELD_SVG}
                <div>
                    <div class="sentry-title">SentryIQ</div>
                    <div class="sentry-subtitle">Financial Fraud Intelligence &amp; Scoring</div>
                </div>
            </div>
            <div class="sentry-status-strip">
                <span class="status-pill">Model: <strong>{escape(model_name)}</strong></span>
                <span class="status-pill">Threshold: <span class="accent">{threshold:.2f}</span></span>
                <span class="status-pill">Features: <strong>{feature_count}</strong></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_intro(title: str, lead: str) -> None:
    """Render a consistent section heading and concise lead paragraph."""
    st.markdown(
        f'<div class="section-intro">'
        f'<div class="section-heading">{escape(title)}</div>'
        f'<p class="section-lead">{escape(lead)}</p>'
        f"</div>",
        unsafe_allow_html=True,
    )


def chart_heading(title: str, caption: str = "") -> None:
    """Render chart title and optional caption outside Plotly to prevent overlap."""
    cap_html = f'<p class="chart-caption">{escape(caption)}</p>' if caption else ""
    st.markdown(
        f'<div class="chart-heading">'
        f'<div class="chart-title">{escape(title)}</div>'
        f"{cap_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def kpi_card(
    label: str,
    value: str,
    sub: str = "",
    value_color: str | None = None,
) -> str:
    """Build HTML for a single responsive KPI card."""
    color_style = f' style="color:{value_color};"' if value_color else ""
    sub_html = f'<div class="kpi-sub">{escape(sub)}</div>' if sub else ""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{escape(label)}</div>'
        f'<div class="kpi-value"{color_style}>{escape(value)}</div>'
        f"{sub_html}"
        f"</div>"
    )


def kpi_grid(cards: list[str]) -> None:
    """Render a responsive CSS grid of KPI cards."""
    st.markdown(f'<div class="kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def style_plotly_figure(
    fig: go.Figure,
    height: int = 340,
    show_legend: bool = True,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    """Apply consistent SentryIQ Plotly styling without internal title/legend overlap."""
    default_margin = dict(
        l=56,
        r=24,
        t=24,
        b=78 if show_legend else 52,
    )
    fig.update_layout(
        title=None,
        paper_bgcolor=BG_PANEL,
        plot_bgcolor=BG_PANEL,
        font=dict(color=TEXT_PRIMARY, size=12),
        height=height,
        margin=margin or default_margin,
        showlegend=show_legend,
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor=BORDER_SUBTLE,
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="left",
            x=0.0,
        ),
        xaxis=dict(
            gridcolor=BORDER_SUBTLE,
            zerolinecolor=BORDER_SUBTLE,
            automargin=True,
            tickfont=dict(color=TEXT_SECONDARY, size=11),
            title_font=dict(color=TEXT_SECONDARY, size=12),
        ),
        yaxis=dict(
            gridcolor=BORDER_SUBTLE,
            zerolinecolor=BORDER_SUBTLE,
            automargin=True,
            tickfont=dict(color=TEXT_SECONDARY, size=11),
            title_font=dict(color=TEXT_SECONDARY, size=12),
        ),
    )
    return fig


def render_plotly_chart(fig: go.Figure) -> None:
    """Render a Plotly chart with responsive width and a clean, minimal toolbar."""
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False},
    )


def render_score_bar(score: float, threshold: float, risk: str) -> None:
    """Render a horizontal score indicator [0, 1] with a threshold marker."""
    clamped_score = max(0.0, min(1.0, score))
    clamped_thresh = max(0.0, min(1.0, threshold))
    bar_color = {
        "Low": LEGIT_COLOR,
        "Medium": RISK_MEDIUM,
        "High": RISK_HIGH,
    }.get(risk, ACCENT_PRIMARY)

    st.markdown(
        f"""
        <div class="score-bar-wrap">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <span class="kpi-label" style="margin:0;">Uncalibrated Score vs. Active Threshold</span>
                <span style="font-size:0.8rem;color:{TEXT_SECONDARY};">
                    Score <strong style="color:{bar_color};">{score:.4f}</strong> / Threshold <strong>{threshold:.2f}</strong>
                </span>
            </div>
            <div class="score-bar-track">
                <div class="score-bar-fill" style="width:{clamped_score * 100:.2f}%;background-color:{bar_color};"></div>
                <div class="score-bar-threshold" style="left:{clamped_thresh * 100:.2f}%;" title="Threshold {threshold:.2f}"></div>
            </div>
            <div class="score-bar-labels">
                <span>0.00 (Lowest Risk)</span>
                <span>Threshold: {threshold:.2f}</span>
                <span>1.00 (Highest Risk)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
