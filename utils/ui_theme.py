"""Professional DBeaver / Linear / VS Code inspired UI theme and Lucide SVG icons."""

from __future__ import annotations

import streamlit as st

DARK_THEME = {
    "bg": "#0f1419",
    "surface": "#161b22",
    "surface_alt": "#1c222b",
    "border": "#262c36",
    "text": "#e6edf3",
    "muted": "#8b949e",
    "accent": "#14b8a6",
    "accent_dim": "rgba(20, 184, 166, 0.14)",
    "success": "#2ea043",
    "warning": "#d29922",
    "danger": "#f85149",
}

LIGHT_THEME = {
    "bg": "#f6f8fa",
    "surface": "#ffffff",
    "surface_alt": "#f0f3f6",
    "border": "#d0d7de",
    "text": "#1f2328",
    "muted": "#656d76",
    "accent": "#0d9488",
    "accent_dim": "rgba(13, 148, 136, 0.10)",
    "success": "#1a7f37",
    "warning": "#9a6700",
    "danger": "#cf222e",
}

# Crisp 16px Lucide-style stroke icons
LUCIDE_ICONS = {
    "Dashboard": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect width="7" height="9" x="3" y="3" rx="1"/><rect width="7" height="5" x="14" y="3" rx="1"/><rect width="7" height="9" x="14" y="12" rx="1"/><rect width="7" height="5" x="3" y="16" rx="1"/></svg>',
    "Database Explorer": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/></svg>',
    "Assistant": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    "Data Quality": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10"/><path d="m9 12 2 2 4-4"/></svg>',
    "Anomaly Detection": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>',
    "Predictive Analytics": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>',
    "SQL Studio": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="4 17 10 11 4 5"/><line x1="12" x2="20" y1="19" y2="19"/></svg>',
    "Reports": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M10 9H8"/><path d="M16 13H8"/><path d="M16 17H8"/></svg>',
}


def get_theme_palette(theme_mode: str = "dark") -> dict[str, str]:
    """Return color palette dictionary for the selected theme mode."""
    return LIGHT_THEME if theme_mode == "light" else DARK_THEME


def apply_workspace_theme(theme_mode: str = "dark") -> None:
    """Inject compact, professional database IDE styling into Streamlit."""
    p = get_theme_palette(theme_mode)
    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {{
        --da-bg: {p['bg']};
        --da-surface: {p['surface']};
        --da-surface-alt: {p['surface_alt']};
        --da-border: {p['border']};
        --da-text: {p['text']};
        --da-muted: {p['muted']};
        --da-accent: {p['accent']};
        --da-accent-dim: {p['accent_dim']};
    }}

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: var(--da-text);
    }}

    .stApp {{
        background-color: var(--da-bg);
    }}

    header[data-testid="stHeader"] {{
        background-color: var(--da-bg) !important;
    }}

    section[data-testid="stMain"] {{
        scroll-padding-top: 4.75rem;
    }}

    section[data-testid="stSidebar"] {{
        background-color: var(--da-surface);
        border-right: 1px solid var(--da-border);
    }}

    .block-container,
    div[data-testid="stMainBlockContainer"] {{
        padding-top: 4.5rem !important;
        padding-bottom: 2rem !important;
        max-width: 1400px;
    }}

    @media (max-width: 768px) {{
        .block-container,
        div[data-testid="stMainBlockContainer"] {{
            padding-top: 4.75rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }}
    }}

    /* Restrained headings */
    h1 {{
        font-size: 1.35rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.015em !important;
        margin-bottom: 0.35rem !important;
        color: var(--da-text) !important;
    }}
    h2 {{
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        color: var(--da-text) !important;
        margin-top: 0.75rem !important;
        margin-bottom: 0.35rem !important;
    }}
    h3 {{
        font-size: 0.92rem !important;
        font-weight: 600 !important;
        color: var(--da-text) !important;
    }}

    /* Compact IDE panels & metrics */
    div[data-testid="stMetric"] {{
        background-color: var(--da-surface);
        border: 1px solid var(--da-border);
        border-radius: 4px;
        padding: 0.65rem 0.85rem;
    }}
    div[data-testid="stMetric"] label {{
        font-size: 0.75rem !important;
        color: var(--da-muted) !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {{
        font-size: 1.25rem !important;
        font-weight: 600 !important;
        color: var(--da-text) !important;
    }}

    /* Sharp buttons */
    .stButton > button, .stDownloadButton > button {{
        border-radius: 4px !important;
        border: 1px solid var(--da-border) !important;
        font-size: 0.84rem !important;
        font-weight: 500 !important;
        padding: 0.35rem 0.85rem !important;
        transition: border-color 0.12s ease, background-color 0.12s ease !important;
    }}
    .stButton > button[kind="primary"] {{
        background-color: var(--da-accent) !important;
        color: #0b1116 !important;
        border-color: var(--da-accent) !important;
        font-weight: 600 !important;
    }}

    /* Monospace code & SQL */
    code, pre, textarea[aria-label*="SQL"] {{
        font-family: 'JetBrains Mono', Consolas, 'Courier New', monospace !important;
        font-size: 0.83rem !important;
    }}

    /* Clean borders on expanders, dataframes, tabs */
    div[data-testid="stExpander"] {{
        background-color: var(--da-surface);
        border: 1px solid var(--da-border);
        border-radius: 4px;
    }}
    div[data-testid="stDataFrame"] {{
        border: 1px solid var(--da-border);
        border-radius: 4px;
    }}

    /* Workspace header bar */
    .da-header {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem 0.75rem;
        width: 100%;
        box-sizing: border-box;
        padding: 0.6rem 0.85rem;
        margin-top: 0;
        margin-bottom: 0.9rem;
        background-color: var(--da-surface);
        border: 1px solid var(--da-border);
        border-radius: 4px;
    }}
    .da-header-title {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.35rem 0.5rem;
        min-width: 0;
        flex: 1 1 auto;
        font-weight: 600;
        font-size: 0.95rem;
        line-height: 1.4;
        color: var(--da-text);
    }}
    .da-header-subtitle {{
        color: var(--da-muted);
        font-weight: 400;
        font-size: 0.82rem;
        line-height: 1.4;
    }}
    .da-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        flex-shrink: 0;
        max-width: 100%;
        padding: 0.15rem 0.5rem;
        border-radius: 3px;
        font-size: 0.75rem;
        font-weight: 500;
        line-height: 1.3;
        border: 1px solid var(--da-border);
        background-color: var(--da-surface-alt);
        color: var(--da-muted);
    }}
    .da-badge-teal {{
        border-color: var(--da-accent);
        background-color: var(--da-accent-dim);
        color: var(--da-accent);
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_section_header(section_name: str, subtitle: str, status_text: str = "") -> None:
    """Render a compact, IDE-style page header with a Lucide icon."""
    icon = LUCIDE_ICONS.get(section_name, "")
    badge_html = (
        f'<span class="da-badge da-badge-teal">{status_text}</span>'
        if status_text
        else ""
    )
    st.markdown(
        f"""
        <div class="da-header">
            <div class="da-header-title">
                <span style="color: var(--da-accent); display:inline-flex; flex-shrink:0;">{icon}</span>
                <span>{section_name}</span>
                <span class="da-header-subtitle">— {subtitle}</span>
            </div>
            {f'<div>{badge_html}</div>' if badge_html else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )

