"""Executive Light Banking Design System (CSS tokens, typography, and crisp SVG icons)."""

from __future__ import annotations

PALETTE = {
    "bg_canvas": "#F4F6F9",
    "bg_surface": "#FFFFFF",
    "bg_subtle": "#F8FAFC",
    "border": "#E2E8F0",
    "border_strong": "#CBD5E1",
    "text_primary": "#0F172A",
    "text_secondary": "#475569",
    "text_muted": "#64748B",
    "brand_navy": "#0F2744",
    "brand_navy_light": "#1E3A5F",
    "accent_teal": "#0F766E",
    "accent_teal_bg": "#CCFBF1",
    "risk_low": "#0F766E",
    "risk_low_bg": "#ECFDF5",
    "risk_low_border": "#A7F3D0",
    "risk_med": "#B45309",
    "risk_med_bg": "#FFFBEB",
    "risk_med_border": "#FDE68A",
    "risk_high": "#BE123C",
    "risk_high_bg": "#FFF1F2",
    "risk_high_border": "#FECDD3",
    "chart_series": ["#0F2744", "#0F766E", "#2563EB", "#B45309"],
}


def svg_icon(name: str, size: int = 18, color: str = "currentColor") -> str:
    """Return a clean, accessible inline Lucide-style SVG icon (`aria-hidden='true'`)."""
    paths = {
        "bank": (
            '<path d="M3 21h18"/>'
            '<path d="M3 10h18"/>'
            '<path d="M5 6l7-3 7 3"/>'
            '<path d="M4 10v11"/>'
            '<path d="M20 10v11"/>'
            '<path d="M8 14v3"/>'
            '<path d="M12 14v3"/>'
            '<path d="M16 14v3"/>'
        ),
        "shield_check": (
            '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
            '<path d="m9 12 2 2 4-4"/>'
        ),
        "alert_triangle": (
            '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>'
            '<path d="M12 9v4"/>'
            '<path d="M12 17h.01"/>'
        ),
        "alert_octagon": (
            '<polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2"/>'
            '<line x1="12" y1="8" x2="12" y2="12"/>'
            '<line x1="12" y1="16" x2="12.01" y2="16"/>'
        ),
        "users": (
            '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/>'
            '<circle cx="9" cy="7" r="4"/>'
            '<path d="M22 21v-2a4 4 0 0 0-3-3.87"/>'
            '<path d="M16 3.13a4 4 0 0 1 0 7.75"/>'
        ),
        "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
        "euro": (
            '<path d="M4 10h12"/>'
            '<path d="M4 14h9"/>'
            '<path d="M19 6a7.7 7.7 0 0 0-5.2-2A7.9 7.9 0 0 0 6 12c0 4.4 3.5 8 7.8 8 2 0 3.8-.8 5.2-2"/>'
        ),
        "target": (
            '<circle cx="12" cy="12" r="10"/>'
            '<circle cx="12" cy="12" r="6"/>'
            '<circle cx="12" cy="12" r="2"/>'
        ),
        "sliders": (
            '<line x1="4" y1="21" x2="4" y2="14"/>'
            '<line x1="4" y1="10" x2="4" y2="3"/>'
            '<line x1="12" y1="21" x2="12" y2="12"/>'
            '<line x1="12" y1="8" x2="12" y2="3"/>'
            '<line x1="20" y1="21" x2="20" y2="16"/>'
            '<line x1="20" y1="12" x2="20" y2="3"/>'
            '<line x1="1" y1="14" x2="7" y2="14"/>'
            '<line x1="9" y1="8" x2="15" y2="8"/>'
            '<line x1="17" y1="16" x2="23" y2="16"/>'
        ),
        "arrow_down_right": (
            '<line x1="7" y1="7" x2="17" y2="17"/>'
            '<polyline points="17 7 17 17 7 17"/>'
        ),
        "arrow_up_right": (
            '<line x1="7" y1="17" x2="17" y2="7"/>'
            '<polyline points="7 7 17 7 17 17"/>'
        ),
        "check_circle": (
            '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>'
            '<polyline points="22 4 12 14.01 9 11.01"/>'
        ),
        "info": (
            '<circle cx="12" cy="12" r="10"/>'
            '<line x1="12" y1="16" x2="12" y2="12"/>'
            '<line x1="12" y1="8" x2="12.01" y2="8"/>'
        ),
        "spark": (
            '<path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/>'
        ),
    }
    inner = paths.get(name, paths["info"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" '
        f'style="flex-shrink:0;vertical-align:middle;">{inner}</svg>'
    )


def get_global_css() -> str:
    """Return Executive Light Banking stylesheet with CSS custom properties."""
    return """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

    :root {
        --bg-canvas: #F4F6F9;
        --bg-surface: #FFFFFF;
        --bg-subtle: #F8FAFC;
        --border: #E2E8F0;
        --border-strong: #CBD5E1;
        --text-primary: #0F172A;
        --text-secondary: #475569;
        --text-muted: #64748B;
        --brand-navy: #0F2744;
        --brand-navy-mid: #1E3A5F;
        --accent-teal: #0F766E;
        --risk-low: #0F766E;
        --risk-low-bg: #ECFDF5;
        --risk-low-border: #A7F3D0;
        --risk-med: #B45309;
        --risk-med-bg: #FFFBEB;
        --risk-med-border: #FDE68A;
        --risk-high: #BE123C;
        --risk-high-bg: #FFF1F2;
        --risk-high-border: #FECDD3;
        --radius-card: 12px;
        --radius-sm: 8px;
        --shadow-card: 0 1px 3px rgba(15, 39, 68, 0.06), 0 1px 2px rgba(15, 39, 68, 0.04);
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text-primary);
    }

    h1, h2, h3, .bank-heading {
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
        letter-spacing: -0.02em;
        color: var(--text-primary);
    }

    .stApp {
        background-color: var(--bg-canvas);
    }

    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1380px !important;
    }

    /* Clean Sidebar */
    section[data-testid="stSidebar"] {
        background-color: var(--bg-surface);
        border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.25rem !important;
    }

    /* Executive App Header */
    .exec-header {
        background: linear-gradient(135deg, #0F2744 0%, #173860 100%);
        color: #FFFFFF;
        border-radius: var(--radius-card);
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 12px rgba(15, 39, 68, 0.14);
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
    }
    .exec-header-left {
        display: flex;
        align-items: center;
        gap: 0.9rem;
    }
    .exec-logo-mark {
        width: 44px;
        height: 44px;
        border-radius: 10px;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.22);
        display: flex;
        align-items: center;
        justify-content: center;
        color: #FFFFFF;
    }
    .exec-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.35rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0;
        line-height: 1.25;
    }
    .exec-subtitle {
        font-size: 0.85rem;
        color: #CBD5E1;
        margin: 0.2rem 0 0 0;
    }
    .exec-pills {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.5rem;
    }
    .exec-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.32rem 0.72rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.2);
        color: #F8FAFC;
        font-family: 'JetBrains Mono', monospace;
    }
    .exec-pill-live {
        background: rgba(16, 185, 129, 0.18);
        border-color: rgba(52, 211, 153, 0.45);
        color: #ECFDF5;
        font-family: 'Inter', sans-serif;
    }
    .live-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #34D399;
        display: inline-block;
    }

    /* Streamlit Tabs Polish (supports both BaseWeb & React Aria / Streamlit 1.69+) */
    .stTabs [role="tablist"],
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.45rem !important;
        background-color: var(--bg-surface) !important;
        padding: 0.4rem !important;
        border-radius: var(--radius-card) !important;
        border: 1px solid var(--border) !important;
        box-shadow: var(--shadow-card) !important;
        margin-bottom: 1.05rem !important;
    }
    .stTabs [role="tab"],
    .stTabs [data-testid="stTab"],
    .stTabs [data-baseweb="tab"] {
        border-radius: var(--radius-sm) !important;
        padding: 0.55rem 1.05rem !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        color: var(--text-secondary) !important;
        border: none !important;
        background-color: transparent !important;
        min-height: 2.45rem !important;
        transition: background-color 150ms ease, color 150ms ease;
    }
    .stTabs [role="tab"]:hover,
    .stTabs [data-testid="stTab"]:hover,
    .stTabs [data-baseweb="tab"]:hover {
        background-color: var(--bg-subtle) !important;
        color: var(--brand-navy) !important;
    }
    .stTabs [role="tab"][aria-selected="true"],
    .stTabs [data-testid="stTab"][aria-selected="true"],
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background-color: var(--brand-navy) !important;
        color: #FFFFFF !important;
    }
    .stTabs [role="tab"][aria-selected="true"] p,
    .stTabs [role="tab"][aria-selected="true"] span,
    .stTabs [data-testid="stTab"][aria-selected="true"] p,
    .stTabs [data-testid="stTab"][aria-selected="true"] span,
    .stTabs [data-baseweb="tab"][aria-selected="true"] p,
    .stTabs [data-baseweb="tab"][aria-selected="true"] span {
        color: #FFFFFF !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Native st.container(border=True) Styled as Executive White Cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--radius-card) !important;
        box-shadow: var(--shadow-card) !important;
        padding: 0.85rem 1.05rem !important;
    }

    /* Surface Cards */
    .bank-card {
        background: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: var(--radius-card);
        padding: 1.15rem 1.25rem;
        box-shadow: var(--shadow-card);
        margin-bottom: 0.85rem;
    }
    .bank-card-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin-bottom: 0.65rem;
    }
    .bank-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-muted);
    }
    .bank-card-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.02rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 0;
    }

    /* Executive KPI Cards */
    .kpi-card {
        background: var(--bg-surface);
        border: 1px solid var(--border);
        border-top: 3px solid var(--brand-navy);
        border-radius: var(--radius-card);
        padding: 0.95rem 1.1rem;
        box-shadow: var(--shadow-card);
        height: 100%;
    }
    .kpi-card.tone-teal { border-top-color: var(--risk-low); }
    .kpi-card.tone-amber { border-top-color: var(--risk-med); }
    .kpi-card.tone-crimson { border-top-color: var(--risk-high); }
    .kpi-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        color: var(--text-muted);
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.45rem;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.55rem;
        font-weight: 600;
        color: var(--text-primary);
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: var(--text-secondary);
        margin-top: 0.35rem;
    }

    /* Customer Profile Strip */
    .profile-strip {
        display: grid;
        grid-template-columns: repeat(6, minmax(0, 1fr));
        gap: 0.65rem;
        background: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: var(--radius-card);
        padding: 0.85rem 1rem;
        box-shadow: var(--shadow-card);
        margin-bottom: 0.9rem;
    }
    @media (max-width: 960px) {
        .profile-strip { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    }
    @media (max-width: 560px) {
        .profile-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .profile-cell {
        border-right: 1px solid var(--border);
        padding-right: 0.65rem;
    }
    .profile-cell:last-child {
        border-right: none;
        padding-right: 0;
    }
    .profile-k {
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--text-muted);
    }
    .profile-v {
        font-size: 0.92rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-top: 0.15rem;
        font-variant-numeric: tabular-nums;
    }
    .profile-sub {
        font-size: 0.74rem;
        color: var(--text-secondary);
    }

    /* Semantic Status & Risk Pills */
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        border: 1px solid transparent;
        white-space: nowrap;
    }
    .pill-low, .pill-ok {
        background: var(--risk-low-bg);
        color: var(--risk-low);
        border-color: var(--risk-low-border);
    }
    .pill-medium, .pill-warning {
        background: var(--risk-med-bg);
        color: var(--risk-med);
        border-color: var(--risk-med-border);
    }
    .pill-high, .pill-retrain {
        background: var(--risk-high-bg);
        color: var(--risk-high);
        border-color: var(--risk-high-border);
    }
    .pill-navy {
        background: #EFF6FF;
        color: var(--brand-navy);
        border-color: #BFDBFE;
    }

    /* Playbook & Driver Lists */
    .playbook-box {
        background: #F8FAFC;
        border: 1px solid var(--border);
        border-left: 4px solid var(--brand-navy);
        border-radius: var(--radius-sm);
        padding: 0.85rem 1rem;
        margin: 0.7rem 0;
    }
    .playbook-title {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--brand-navy);
        display: flex;
        align-items: center;
        gap: 0.4rem;
        margin-bottom: 0.35rem;
    }
    .playbook-text {
        font-size: 0.9rem;
        color: var(--text-primary);
        line-height: 1.5;
        margin: 0;
    }
    .driver-list {
        list-style: none;
        padding: 0;
        margin: 0.45rem 0 0 0;
    }
    .driver-item {
        display: flex;
        align-items: flex-start;
        gap: 0.5rem;
        padding: 0.4rem 0;
        border-bottom: 1px dashed var(--border);
        font-size: 0.86rem;
        color: var(--text-primary);
        line-height: 1.45;
    }
    .driver-item:last-child { border-bottom: none; }

    /* Before/After Simulation Delta Banner */
    .delta-banner {
        border-radius: var(--radius-card);
        padding: 1rem 1.2rem;
        border: 1px solid var(--border);
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.85rem;
        margin: 0.85rem 0;
    }
    .delta-banner.improved {
        background: var(--risk-low-bg);
        border-color: var(--risk-low-border);
    }
    .delta-banner.worsened {
        background: var(--risk-high-bg);
        border-color: var(--risk-high-border);
    }
    .delta-banner.neutral {
        background: var(--bg-subtle);
        border-color: var(--border-strong);
    }
    .delta-metric {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.15rem;
        font-weight: 700;
        color: var(--text-primary);
    }

    /* Monitoring Status Banner */
    .status-banner {
        border-radius: var(--radius-card);
        padding: 0.95rem 1.2rem;
        border: 1px solid transparent;
        display: flex;
        align-items: flex-start;
        gap: 0.75rem;
        margin-bottom: 1rem;
    }
    .status-banner.ok {
        background: var(--risk-low-bg);
        border-color: var(--risk-low-border);
        color: #065F46;
    }
    .status-banner.warning {
        background: var(--risk-med-bg);
        border-color: var(--risk-med-border);
        color: #92400E;
    }
    .status-banner.retrain {
        background: var(--risk-high-bg);
        border-color: var(--risk-high-border);
        color: #9F1239;
    }
    .status-banner-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 700;
        font-size: 0.96rem;
        margin: 0 0 0.2rem 0;
    }
    .status-banner-body {
        font-size: 0.86rem;
        margin: 0;
        line-height: 1.45;
    }

    /* Persona Card Grid (equal heights across 3-column desktop grid) */
    .persona-card {
        background: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: var(--radius-card);
        padding: 1.1rem 1.2rem;
        box-shadow: var(--shadow-card);
        min-height: 418px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .persona-card .bank-card-title {
        min-height: 2.6rem;
        line-height: 1.3;
    }
    .spec-grid {
        display: flex;
        flex-direction: column;
        gap: 0;
        margin-top: 0.35rem;
    }
    .spec-row {
        display: grid;
        grid-template-columns: 175px 1fr;
        gap: 0.75rem;
        padding: 0.52rem 0;
        border-bottom: 1px dashed var(--border);
        font-size: 0.86rem;
        line-height: 1.45;
        align-items: start;
    }
    .spec-row:last-child { border-bottom: none; }
    .spec-key {
        font-weight: 700;
        color: var(--brand-navy);
    }
    .spec-val {
        color: var(--text-primary);
    }
    @media (max-width: 640px) {
        .spec-row { grid-template-columns: 1fr; gap: 0.15rem; }
    }
    .persona-stats {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.45rem;
        margin: 0.75rem 0;
        padding: 0.65rem;
        background: var(--bg-subtle);
        border-radius: var(--radius-sm);
        border: 1px solid var(--border);
    }
    .persona-stat-k {
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        color: var(--text-muted);
    }
    .persona-stat-v {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.92rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-top: 0.1rem;
    }

    /* Form & Button Polish */
    div[data-testid="stForm"] {
        background: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: var(--radius-card);
        padding: 1.15rem 1.25rem;
        box-shadow: var(--shadow-card);
    }
    .stButton > button {
        border-radius: var(--radius-sm);
        font-weight: 600;
        min-height: 2.5rem;
        transition: all 140ms ease;
    }
    .stButton > button[kind="primary"] {
        background-color: var(--brand-navy);
        border-color: var(--brand-navy);
        color: #FFFFFF;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: var(--brand-navy-mid);
        border-color: var(--brand-navy-mid);
    }

    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            transition: none !important;
            animation: none !important;
        }
    }
    </style>
    """
