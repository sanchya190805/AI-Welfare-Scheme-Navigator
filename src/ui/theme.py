"""Enterprise design system, light-mode lock, cards, and Plotly layout utilities."""
from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

PALETTE = {
    "bg": "#F6F7F9",
    "surface": "#FFFFFF",
    "surface_alt": "#F0F3F7",
    "border": "#DCE2EA",
    "navy": "#0F2744",
    "navy_soft": "#1B3B62",
    "slate": "#355C7D",
    "teal": "#0E7C7B",
    "teal_soft": "#E6F4F3",
    "text": "#17202A",
    "muted": "#52606D",
    "success_bg": "#E8F5EE",
    "success_fg": "#116A4B",
    "warn_bg": "#FEF5E7",
    "warn_fg": "#9A6700",
    "danger_bg": "#FDECEC",
    "danger_fg": "#9E2A2B",
}


def inject_theme() -> None:
    """Apply clean, high-contrast enterprise SaaS styling."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {PALETTE["bg"]};
            color: {PALETTE["text"]};
        }}
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {PALETTE["navy"]} 0%, #0B1E36 100%);
            color: #F4F6F9;
            border-right: 1px solid #1E3A5F;
        }}
        section[data-testid="stSidebar"] * {{
            color: #E8EEF5 !important;
        }}
        section[data-testid="stSidebar"] .stRadio > div {{
            gap: 0.2rem;
        }}
        section[data-testid="stSidebar"] .stRadio label {{
            padding: 0.4rem 0.65rem;
            border-radius: 7px;
            transition: background 0.15s ease;
        }}
        section[data-testid="stSidebar"] .stRadio label:hover {{
            background: rgba(255, 255, 255, 0.08);
        }}
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }}
        h1, h2, h3, h4 {{
            color: {PALETTE["navy"]};
            letter-spacing: -0.015em;
            font-weight: 650;
        }}
        /* High-contrast buttons regardless of OS theme */
        .stButton > button,
        .stFormSubmitButton > button,
        .stDownloadButton > button {{
            background-color: {PALETTE["surface"]} !important;
            color: {PALETTE["navy"]} !important;
            border: 1px solid {PALETTE["border"]} !important;
            border-radius: 7px !important;
            font-weight: 600 !important;
            padding: 0.48rem 0.9rem !important;
            box-shadow: 0 1px 2px rgba(15, 39, 68, 0.05) !important;
            transition: all 0.15s ease !important;
        }}
        .stButton > button:hover,
        .stFormSubmitButton > button:hover,
        .stDownloadButton > button:hover {{
            border-color: {PALETTE["teal"]} !important;
            background-color: {PALETTE["teal_soft"]} !important;
            color: {PALETTE["navy"]} !important;
        }}
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"] {{
            background-color: {PALETTE["navy"]} !important;
            color: #FFFFFF !important;
            border-color: {PALETTE["navy"]} !important;
        }}
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover {{
            background-color: {PALETTE["teal"]} !important;
            border-color: {PALETTE["teal"]} !important;
            color: #FFFFFF !important;
        }}
        /* Polished tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.45rem;
            border-bottom: 1px solid {PALETTE["border"]};
            padding-bottom: 0.1rem;
        }}
        .stTabs [data-baseweb="tab"] {{
            background: transparent;
            border-radius: 6px 6px 0 0;
            padding: 0.45rem 0.95rem;
            color: {PALETTE["muted"]};
            font-weight: 600;
        }}
        .stTabs [aria-selected="true"] {{
            background: {PALETTE["surface"]} !important;
            color: {PALETTE["navy"]} !important;
            border-bottom: 2px solid {PALETTE["teal"]} !important;
        }}
        /* Frame charts, expanders, and tables cleanly */
        div[data-testid="stPlotlyChart"],
        div[data-testid="stDataFrame"] {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 9px;
            padding: 0.45rem 0.6rem;
            box-shadow: 0 1px 2px rgba(15, 39, 68, 0.03);
        }}
        .wiq-header {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 4px solid {PALETTE["teal"]};
            border-radius: 9px;
            padding: 1rem 1.25rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 1px 3px rgba(15, 39, 68, 0.04);
        }}
        .wiq-kicker {{
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: {PALETTE["teal"]};
            margin-bottom: 0.22rem;
        }}
        .wiq-title {{
            font-size: 1.6rem;
            font-weight: 700;
            color: {PALETTE["navy"]};
            margin: 0;
            line-height: 1.25;
        }}
        .wiq-subtitle {{
            font-size: 0.92rem;
            color: {PALETTE["muted"]};
            margin-top: 0.3rem;
            line-height: 1.45;
        }}
        .wiq-kpi {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-top: 3px solid {PALETTE["teal"]};
            border-radius: 9px;
            padding: 0.9rem 1rem;
            box-shadow: 0 1px 2px rgba(15, 39, 68, 0.04);
            height: 100%;
        }}
        .wiq-kpi-label {{
            font-size: 0.74rem;
            color: {PALETTE["muted"]};
            text-transform: uppercase;
            letter-spacing: 0.05em;
            font-weight: 700;
        }}
        .wiq-kpi-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {PALETTE["navy"]};
            margin-top: 0.2rem;
        }}
        .wiq-kpi-sub {{
            font-size: 0.78rem;
            color: {PALETTE["muted"]};
            margin-top: 0.15rem;
        }}
        .wiq-scheme-card {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 9px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.55rem;
            box-shadow: 0 1px 2px rgba(15, 39, 68, 0.04);
        }}
        .wiq-card-top {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 0.5rem;
            margin-bottom: 0.45rem;
        }}
        .wiq-card-title {{
            font-size: 1.02rem;
            font-weight: 700;
            color: {PALETTE["navy"]};
            line-height: 1.3;
        }}
        .wiq-pill {{
            display: inline-block;
            background: {PALETTE["teal_soft"]};
            color: {PALETTE["teal"]};
            border: 1px solid #C2E3E1;
            border-radius: 999px;
            padding: 0.14rem 0.55rem;
            font-size: 0.72rem;
            font-weight: 600;
            white-space: nowrap;
        }}
        .wiq-pill-neutral {{
            display: inline-block;
            background: {PALETTE["surface_alt"]};
            color: {PALETTE["navy"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 5px;
            padding: 0.14rem 0.5rem;
            font-size: 0.74rem;
            font-weight: 600;
            margin-right: 0.35rem;
            margin-top: 0.25rem;
        }}
        .wiq-card-body {{
            font-size: 0.87rem;
            color: {PALETTE["text"]};
            line-height: 1.45;
            margin-bottom: 0.45rem;
        }}
        .wiq-card-meta {{
            font-size: 0.79rem;
            color: {PALETTE["muted"]};
            margin-top: 0.35rem;
        }}
        .wiq-badge {{
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 5px;
            font-size: 0.8rem;
            font-weight: 600;
        }}
        .wiq-badge-ok {{
            background: {PALETTE["success_bg"]};
            color: {PALETTE["success_fg"]};
        }}
        .wiq-badge-warn {{
            background: {PALETTE["warn_bg"]};
            color: {PALETTE["warn_fg"]};
        }}
        .wiq-badge-fail {{
            background: {PALETTE["danger_bg"]};
            color: {PALETTE["danger_fg"]};
        }}
        .wiq-sidebar-status {{
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 8px;
            padding: 0.65rem 0.75rem;
            font-size: 0.78rem;
            line-height: 1.5;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(kicker: str, title: str, subtitle: str) -> None:
    """Render a crisp enterprise header banner."""
    st.markdown(
        f"""
        <div class="wiq-header">
            <div class="wiq-kicker">{html.escape(kicker)}</div>
            <div class="wiq-title">{html.escape(title)}</div>
            <div class="wiq-subtitle">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str | int, subtext: str = "") -> None:
    """Render a crisp KPI metric card."""
    st.markdown(
        f"""
        <div class="wiq-kpi">
            <div class="wiq-kpi-label">{html.escape(str(label))}</div>
            <div class="wiq-kpi-value">{html.escape(str(value))}</div>
            <div class="wiq-kpi-sub">{html.escape(str(subtext))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_scheme_card(
    title: str,
    category: str,
    beneficiary: str,
    benefit_label: str,
    age_note: str,
    docs_count: int,
    official_portal: str,
) -> None:
    """Render a structured scheme summary card."""
    st.markdown(
        f"""
        <div class="wiq-scheme-card">
            <div class="wiq-card-top">
                <div class="wiq-card-title">{html.escape(title)}</div>
                <span class="wiq-pill">{html.escape(category)}</span>
            </div>
            <div class="wiq-card-body">{html.escape(beneficiary)}</div>
            <div>
                <span class="wiq-pill-neutral">{html.escape(benefit_label)}</span>
                <span class="wiq-pill-neutral">{docs_count} docs required</span>
            </div>
            <div class="wiq-card-meta">
                <strong>Age:</strong> {html.escape(age_note)}<br/>
                <strong>Portal:</strong> {html.escape(official_portal)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(status: str) -> str:
    """Return semantic HTML badge for eligibility status."""
    if status == "Eligible":
        cls = "wiq-badge-ok"
    elif status.startswith("Potentially Eligible"):
        cls = "wiq-badge-warn"
    else:
        cls = "wiq-badge-fail"
    return f'<span class="wiq-badge {cls}">{html.escape(status)}</span>'


def apply_plotly_theme(fig: go.Figure, height: int = 360) -> go.Figure:
    """Force crisp light-mode typography, high-contrast labels, and clean margins on Plotly charts."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=16, r=28, t=54, b=40),
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["surface"],
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", color=PALETTE["text"], size=12),
        title=dict(font=dict(size=14, color=PALETTE["navy"]), x=0.01, xanchor="left"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=PALETTE["text"], size=11),
            bgcolor="rgba(255,255,255,0)",
        ),
        hoverlabel=dict(bgcolor=PALETTE["navy"], font_color="#FFFFFF", font_size=12),
    )
    fig.update_xaxes(
        automargin=True,
        showgrid=True,
        gridcolor="#E6EBF1",
        zerolinecolor="#CBD5E1",
        tickfont=dict(color=PALETTE["text"], size=11),
        title_font=dict(color=PALETTE["navy"], size=12),
    )
    fig.update_yaxes(
        automargin=True,
        showgrid=True,
        gridcolor="#E6EBF1",
        zerolinecolor="#CBD5E1",
        tickfont=dict(color=PALETTE["text"], size=11),
        title_font=dict(color=PALETTE["navy"], size=12),
    )
    return fig
