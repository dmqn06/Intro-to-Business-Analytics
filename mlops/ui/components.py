"""Reusable Executive Light Banking HTML cards and Plotly visualizations."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

try:
    from mlops.ui.theme import PALETTE, svg_icon
except ImportError:
    from theme import PALETTE, svg_icon


def _esc(val: Any) -> str:
    return html.escape(str(val))


def risk_pill_html(tier: str) -> str:
    t = str(tier).strip()
    low = t.lower()
    if low == "low":
        cls, icon, color = "pill-low", "shield_check", PALETTE["risk_low"]
    elif low == "medium":
        cls, icon, color = "pill-medium", "alert_triangle", PALETTE["risk_med"]
    else:
        cls, icon, color = "pill-high", "alert_octagon", PALETTE["risk_high"]
    return f'<span class="pill {cls}">{svg_icon(icon, 14, color)} {_esc(t)} Risk</span>'


def cohort_pill_html(avg_prob: float) -> str:
    """Segment-level churn cohort label (distinct from individual >65% High Risk badges)."""
    if avg_prob >= 0.25:
        cls, icon, color, label = "pill-high", "alert_octagon", PALETTE["risk_high"], "Elevated Churn Cohort"
    elif avg_prob >= 0.18:
        cls, icon, color, label = "pill-medium", "alert_triangle", PALETTE["risk_med"], "Moderate Churn Cohort"
    else:
        cls, icon, color, label = "pill-low", "shield_check", PALETTE["risk_low"], "Low Churn Cohort"
    return f'<span class="pill {cls}">{svg_icon(icon, 14, color)} {label}</span>'


def render_app_header_html(health: dict[str, Any]) -> str:
    auc = health.get("baseline_metrics", {}).get("roc_auc", 0.0)
    th = health.get("decision_threshold", 0.28)
    model_short = "LightGBM" if "LGBM" in str(health.get("selected_model", "")) else str(health.get("selected_model", "Classifier"))
    seg_short = str(health.get("segmentation_model", "KMeans (k=3)"))
    ver = health.get("model_version", "1.0.0")
    return f"""
    <div class="exec-header">
        <div class="exec-header-left">
            <div class="exec-logo-mark">{svg_icon("bank", 22, "#FFFFFF")}</div>
            <div>
                <h1 class="exec-title">Digital Bank Retention Workbench</h1>
                <p class="exec-subtitle">Customer Churn Risk Lookup, What-If Intervention Simulator &amp; Evidently Drift Monitor</p>
            </div>
        </div>
        <div class="exec-pills">
            <span class="exec-pill exec-pill-live"><span class="live-dot"></span> API Live · v{_esc(ver)}</span>
            <span class="exec-pill">{_esc(model_short)} · AUC {auc:.4f}</span>
            <span class="exec-pill">{_esc(seg_short)}</span>
            <span class="exec-pill">Threshold {th:.2f}</span>
        </div>
    </div>
    """


def render_kpi_card_html(
    label: str,
    value: str,
    subtext: str,
    tone: str = "navy",
    icon: str = "activity",
) -> str:
    tone_cls = f"tone-{tone}" if tone in ("teal", "amber", "crimson") else ""
    color_map = {
        "teal": PALETTE["risk_low"],
        "amber": PALETTE["risk_med"],
        "crimson": PALETTE["risk_high"],
        "navy": PALETTE["brand_navy"],
    }
    ic_color = color_map.get(tone, PALETTE["brand_navy"])
    return f"""
    <div class="kpi-card {tone_cls}">
        <div class="kpi-top">
            <span>{_esc(label)}</span>
            {svg_icon(icon, 16, ic_color)}
        </div>
        <div class="kpi-value">{_esc(value)}</div>
        <div class="kpi-sub">{_esc(subtext)}</div>
    </div>
    """


def render_customer_profile_strip_html(profile: dict[str, Any]) -> str:
    cid = int(profile["customer_id"])
    country = _esc(profile.get("country", "—"))
    region = _esc(profile.get("branch_region", "—"))
    age = int(profile.get("age", 0))
    gender = _esc(profile.get("gender", "—"))
    tenure = int(profile.get("tenure", 0))
    balance = float(profile.get("balance", 0.0))
    salary = float(profile.get("estimated_salary", 0.0))
    products = int(profile.get("products_number", 1))
    card = "Credit Card" if int(profile.get("credit_card", 0)) == 1 else "No Card"
    active = "Active Member" if int(profile.get("active_member", 0)) == 1 else "Inactive Member"
    dev_os = _esc(profile.get("device_os", "Unknown"))
    tx12 = int(profile.get("tx_count_12m", 0))
    rec = float(profile.get("recency_days", 0.0))

    return f"""
    <div class="profile-strip">
        <div class="profile-cell">
            <div class="profile-k">Customer ID</div>
            <div class="profile-v">#{cid}</div>
            <div class="profile-sub">{gender}, {age} yrs · {tenure}y tenure</div>
        </div>
        <div class="profile-cell">
            <div class="profile-k">Market &amp; Region</div>
            <div class="profile-v">{country}</div>
            <div class="profile-sub">{region}</div>
        </div>
        <div class="profile-cell">
            <div class="profile-k">Account Balance</div>
            <div class="profile-v">EUR {balance:,.0f}</div>
            <div class="profile-sub">Est. Salary EUR {salary:,.0f}</div>
        </div>
        <div class="profile-cell">
            <div class="profile-k">Product Holding</div>
            <div class="profile-v">{products} Product{"s" if products != 1 else ""}</div>
            <div class="profile-sub">{card}</div>
        </div>
        <div class="profile-cell">
            <div class="profile-k">Engagement Status</div>
            <div class="profile-v">{active}</div>
            <div class="profile-sub">Platform: {dev_os}</div>
        </div>
        <div class="profile-cell">
            <div class="profile-k">2025 Activity</div>
            <div class="profile-v">{tx12} Transactions</div>
            <div class="profile-sub">Recency: {rec:.1f} days</div>
        </div>
    </div>
    """


def render_prediction_card_html(pred: dict[str, Any], label_prefix: str = "Live Risk Assessment") -> str:
    prob_pct = float(pred["churn_probability"]) * 100.0
    th_pct = float(pred["decision_threshold"]) * 100.0
    outcome = "Likely to Churn (Action Needed)" if int(pred["predicted_churn"]) == 1 else "Projected to Retain"
    driver_items: list[str] = []
    for d in pred.get("top_risk_factors", []):
        d_str = str(d)
        if d_str.startswith("Increases risk"):
            ic = svg_icon("arrow_up_right", 14, PALETTE["risk_high"])
        elif d_str.startswith("Reduces risk"):
            ic = svg_icon("arrow_down_right", 14, PALETTE["risk_low"])
        else:
            ic = svg_icon("activity", 14, PALETTE["brand_navy"])
        driver_items.append(f'<li class="driver-item">{ic} <span>{_esc(d_str)}</span></li>')
    drivers_html = "".join(driver_items)
    return f"""
    <div class="bank-card">
        <div class="bank-card-header">
            <div>
                <div class="bank-eyebrow">{_esc(label_prefix)}</div>
                <h3 class="bank-card-title">Segment C{int(pred['segment_id'])} · {_esc(pred['persona_name'])}</h3>
            </div>
            {risk_pill_html(pred['risk_tier'])}
        </div>
        <p style="font-size:0.86rem;color:#475569;margin:0 0 0.6rem 0;">
            {_esc(pred['persona_description'])} &nbsp;·&nbsp;
            <strong>{_esc(outcome)}</strong>
            (Score <code style="font-family:'JetBrains Mono',monospace;">{prob_pct:.1f}%</code> vs threshold <code style="font-family:'JetBrains Mono',monospace;">{th_pct:.0f}%</code>)
        </p>
        <div class="playbook-box">
            <div class="playbook-title">{svg_icon("target", 14, PALETTE["brand_navy"])} Recommended Retention Playbook</div>
            <p class="playbook-text">{_esc(pred['recommended_action'])}</p>
        </div>
        <div class="bank-eyebrow" style="margin-top:0.8rem;">Top Model Attributions (Exact LightGBM TreeSHAP)</div>
        <ul class="driver-list">{drivers_html}</ul>
    </div>
    """


def render_delta_banner_html(orig: dict[str, Any], sim: dict[str, Any]) -> str:
    p0 = float(orig["churn_probability"]) * 100.0
    p1 = float(sim["churn_probability"]) * 100.0
    diff = p1 - p0
    if diff <= -1.0:
        cls, icon, ic_col, verb = "improved", "arrow_down_right", PALETTE["risk_low"], "Risk Reduced"
    elif diff >= 1.0:
        cls, icon, ic_col, verb = "worsened", "arrow_up_right", PALETTE["risk_high"], "Risk Increased"
    else:
        cls, icon, ic_col, verb = "neutral", "activity", PALETTE["text_secondary"], "Minimal Change"

    seg_changed = int(orig["segment_id"]) != int(sim["segment_id"])
    seg_note = (
        f"Persona shifted: C{orig['segment_id']} ({_esc(orig['persona_name'])}) &rarr; "
        f"<strong>C{sim['segment_id']} ({_esc(sim['persona_name'])})</strong>"
        if seg_changed
        else f"Persona unchanged: C{sim['segment_id']} ({_esc(sim['persona_name'])})"
    )
    sign = "+" if diff > 0 else ""
    return f"""
    <div class="delta-banner {cls}">
        <div>
            <div class="bank-eyebrow" style="display:flex;align-items:center;gap:0.35rem;color:{ic_col};">
                {svg_icon(icon, 15, ic_col)} What-If Intervention Impact · {verb}
            </div>
            <div class="delta-metric" style="margin-top:0.2rem;">
                {p0:.1f}% &rarr; {p1:.1f}% &nbsp;({sign}{diff:.1f} pts)
            </div>
            <div style="font-size:0.82rem;color:#475569;margin-top:0.2rem;">{seg_note}</div>
        </div>
        <div style="display:flex;align-items:center;gap:0.5rem;">
            {risk_pill_html(orig['risk_tier'])}
            <span style="font-weight:700;color:#64748B;">&rarr;</span>
            {risk_pill_html(sim['risk_tier'])}
        </div>
    </div>
    """


def build_risk_gauge(prob: float, threshold: float, title: str = "Churn Risk Score") -> go.Figure:
    prob_pct = float(prob) * 100.0
    th_pct = float(threshold) * 100.0
    bar_color = (
        PALETTE["risk_low"]
        if prob_pct <= th_pct
        else (PALETTE["risk_med"] if prob_pct <= 65.0 else PALETTE["risk_high"])
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 36, "family": "JetBrains Mono, monospace", "color": PALETTE["text_primary"]}},
            title={"text": title, "font": {"size": 14, "family": "Plus Jakarta Sans, sans-serif", "color": PALETTE["text_secondary"]}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": PALETTE["border_strong"], "dtick": 25},
                "bar": {"color": bar_color, "thickness": 0.30},
                "bgcolor": "#FFFFFF",
                "borderwidth": 1,
                "bordercolor": PALETTE["border"],
                "steps": [
                    {"range": [0, th_pct], "color": "#ECFDF5"},
                    {"range": [th_pct, 65], "color": "#FFFBEB"},
                    {"range": [65, 100], "color": "#FFF1F2"},
                ],
                "threshold": {
                    "line": {"color": PALETTE["brand_navy"], "width": 3},
                    "thickness": 0.82,
                    "value": th_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=255,
        margin=dict(l=30, r=34, t=46, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=PALETTE["text_primary"]),
    )
    return fig


def render_persona_card_html(
    cid: str,
    info: dict[str, Any],
    count: int,
    avg_prob: float,
    balance_at_risk: float,
) -> str:
    return f"""
    <div class="persona-card">
        <div class="bank-card-header">
            <span class="pill pill-navy">Cluster C{_esc(cid)}</span>
            {cohort_pill_html(avg_prob)}
        </div>
        <h3 class="bank-card-title" style="margin-bottom:0.35rem;">{_esc(info['persona_name'])}</h3>
        <p style="font-size:0.84rem;color:#475569;line-height:1.5;margin:0;">{_esc(info['description'])}</p>
        <div class="persona-stats">
            <div>
                <div class="persona-stat-k">Sample Size</div>
                <div class="persona-stat-v">{count}</div>
            </div>
            <div>
                <div class="persona-stat-k">Avg Churn Risk</div>
                <div class="persona-stat-v">{avg_prob * 100:.1f}%</div>
            </div>
            <div>
                <div class="persona-stat-k">EUR At Risk</div>
                <div class="persona-stat-v">&euro;{balance_at_risk / 1000:.0f}k</div>
            </div>
        </div>
        <div class="playbook-box" style="margin:0;">
            <div class="playbook-title">{svg_icon("target", 13, PALETTE["brand_navy"])} Retention Playbook</div>
            <p class="playbook-text" style="font-size:0.83rem;">{_esc(info['recommended_action'])}</p>
        </div>
    </div>
    """


def build_portfolio_charts(portfolio_df: pd.DataFrame, threshold: float) -> tuple[go.Figure, go.Figure]:
    tier_order = ["Low", "Medium", "High"]
    counts = (
        portfolio_df.groupby(["persona_name", "risk_tier"], as_index=False)
        .size()
        .rename(columns={"size": "Customers"})
    )
    fig_tier = px.bar(
        counts,
        x="persona_name",
        y="Customers",
        color="risk_tier",
        barmode="group",
        category_orders={"risk_tier": tier_order},
        color_discrete_map={
            "Low": PALETTE["risk_low"],
            "Medium": PALETTE["risk_med"],
            "High": PALETTE["risk_high"],
        },
        title="Risk Tier Mix by Customer Persona",
    )
    fig_tier.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        xaxis_title="",
        yaxis_title="Customers",
        legend_title="Risk Tier",
        height=350,
        margin=dict(l=16, r=16, t=48, b=16),
        font=dict(family="Inter, sans-serif", color=PALETTE["text_primary"]),
        yaxis=dict(gridcolor=PALETTE["border"]),
    )

    plot_df = portfolio_df.copy()
    plot_df["prob_pct"] = (plot_df["churn_probability"] * 100).round(1)
    plot_df["balance_plot"] = plot_df["balance"].clip(lower=1500.0)
    fig_scat = px.scatter(
        plot_df,
        x="prob_pct",
        y="balance",
        color="persona_name",
        size="balance_plot",
        size_max=18,
        hover_data={"customer_id": True, "country": True, "risk_tier": True, "prob_pct": ":.1f", "balance": ":,.0f", "balance_plot": False},
        color_discrete_sequence=PALETTE["chart_series"],
        title="Deposit Exposure (EUR) vs. Churn Risk (%)",
    )
    fig_scat.add_vline(
        x=threshold * 100.0,
        line_dash="dash",
        line_color=PALETTE["risk_high"],
        annotation_text=f"Threshold {threshold*100:.0f}%",
        annotation_position="top right",
    )
    fig_scat.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        xaxis_title="Predicted Churn Probability (%)",
        yaxis_title="Account Balance (EUR)",
        legend_title="Persona",
        height=350,
        margin=dict(l=16, r=16, t=48, b=16),
        font=dict(family="Inter, sans-serif", color=PALETTE["text_primary"]),
        xaxis=dict(gridcolor=PALETTE["border"], range=[0, 100]),
        yaxis=dict(gridcolor=PALETTE["border"]),
    )
    return fig_tier, fig_scat


def _unique_period_labels(labels: list[str]) -> list[str]:
    counts: dict[str, int] = {}
    out: list[str] = []
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
        out.append(lbl if counts[lbl] == 1 else f"{lbl} (#{counts[lbl]})")
    return out


def build_monitoring_charts(
    runs_df: pd.DataFrame,
    thresholds: dict[str, Any],
    baseline_metrics: dict[str, Any],
) -> tuple[go.Figure, go.Figure]:
    plot_runs = runs_df.copy()
    plot_runs["x_label"] = _unique_period_labels(plot_runs["period_label"].astype(str).tolist())
    warn_pct = float(thresholds["data_drift_share_warning"]) * 100.0
    retrain_pct = float(thresholds["data_drift_share_retrain"]) * 100.0
    y_max = max(72.0, float(plot_runs["drift_pct"].max()) + 14.0)

    fig_d = go.Figure()
    fig_d.add_hrect(y0=0, y1=warn_pct, fillcolor="#ECFDF5", opacity=0.45, line_width=0)
    fig_d.add_hrect(y0=warn_pct, y1=retrain_pct, fillcolor="#FFFBEB", opacity=0.55, line_width=0)
    fig_d.add_hrect(y0=retrain_pct, y1=y_max, fillcolor="#FFF1F2", opacity=0.55, line_width=0)
    fig_d.add_trace(
        go.Bar(
            x=plot_runs["x_label"],
            y=plot_runs["drift_pct"],
            marker_color=[
                PALETTE["risk_low"] if s == "OK" else (PALETTE["risk_med"] if s == "WARNING" else PALETTE["risk_high"])
                for s in plot_runs["status"]
            ],
            text=[f"{v:.1f}%" for v in plot_runs["drift_pct"]],
            textposition="outside",
            name="Drifted Features (%)",
        )
    )
    fig_d.add_hline(y=warn_pct, line_dash="dash", line_color=PALETTE["risk_med"], annotation_text=f"Warning ({warn_pct:.0f}%)")
    fig_d.add_hline(y=retrain_pct, line_dash="dash", line_color=PALETTE["risk_high"], annotation_text=f"Retrain ({retrain_pct:.0f}%)")
    fig_d.update_layout(
        title="Input Feature Drift Share Over Time (%)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        yaxis_title="Drifted Features (%)",
        yaxis_range=[0, y_max],
        height=345,
        margin=dict(l=16, r=16, t=48, b=16),
        font=dict(family="Inter, sans-serif", color=PALETTE["text_primary"]),
        yaxis=dict(gridcolor=PALETTE["border"]),
    )

    labeled_df = plot_runs.dropna(subset=["roc_auc"])
    auc_trigger = float(baseline_metrics["roc_auc"]) - float(thresholds["roc_auc_drop_retrain"])
    fig_p = go.Figure()
    if not labeled_df.empty:
        fig_p.add_trace(
            go.Scatter(
                x=labeled_df["x_label"],
                y=labeled_df["roc_auc"],
                mode="lines+markers",
                name="ROC-AUC",
                line=dict(color=PALETTE["brand_navy"], width=3),
                marker=dict(size=8),
            )
        )
        fig_p.add_trace(
            go.Scatter(
                x=labeled_df["x_label"],
                y=labeled_df["f1"],
                mode="lines+markers",
                name="F1 Score",
                line=dict(color=PALETTE["accent_teal"], width=3),
                marker=dict(size=8),
            )
        )
        fig_p.add_hline(
            y=auc_trigger,
            line_dash="dash",
            line_color=PALETTE["risk_high"],
            annotation_text=f"ROC-AUC Retrain Trigger ({auc_trigger:.3f})",
            annotation_position="bottom left",
            annotation_bgcolor="rgba(255,255,255,0.92)",
            annotation_font=dict(size=11, color=PALETTE["risk_high"]),
        )
    fig_p.update_layout(
        title="Classification Performance Over Time (Labeled Batches)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        yaxis_title="Metric Score",
        yaxis_range=[0.35, 1.0],
        height=345,
        hovermode="x unified",
        margin=dict(l=16, r=16, t=48, b=16),
        font=dict(family="Inter, sans-serif", color=PALETTE["text_primary"]),
        yaxis=dict(gridcolor=PALETTE["border"]),
    )
    return fig_d, fig_p


def build_top_drifted_features_chart(sel_run: dict[str, Any]) -> go.Figure | None:
    """Plot unified statistical drift strength (-log10 p-value) across K-S & Chi-square tests."""
    import math

    drifted = sel_run.get("details", {}).get("top_drifted_features", [])
    if not drifted:
        return None
    df = pd.DataFrame(drifted)
    # Unified monotonic severity: -log10(p) capped at 12.0 so stronger drift = longer bar
    df["severity"] = [
        min(12.0, -math.log10(max(float(v), 1e-12)))
        for v in df["value"]
    ]
    df["p_label"] = [
        "p < 1e-12" if float(v) < 1e-12 else f"p = {float(v):.4g}"
        for v in df["value"]
    ]
    df = df.sort_values(["severity", "feature"], ascending=[True, False])
    max_sev = max(float(df["severity"].max()), 2.5)

    fig = go.Figure(
        go.Bar(
            x=df["severity"],
            y=df["feature"],
            orientation="h",
            marker_color=PALETTE["brand_navy_light"],
            text=df["p_label"],
            textposition="outside",
            cliponaxis=False,
            customdata=list(zip(df["p_label"], df["method"], df["threshold"])),
            hovertemplate="<b>%{y}</b><br>%{customdata[0]} (-log10 p = %{x:.2f})<br>Test: %{customdata[1]} (alpha=%{customdata[2]})<extra></extra>",
        )
    )
    fig.add_vline(
        x=2.0,
        line_dash="dot",
        line_color=PALETTE["risk_high"],
        annotation_text="alpha = 0.01",
        annotation_position="top right",
        annotation_yshift=12,
        annotation_bgcolor="rgba(255,255,255,0.95)",
        annotation_bordercolor=PALETTE["risk_high"],
        annotation_borderwidth=1,
        annotation_borderpad=2,
        annotation_font=dict(size=10, color=PALETTE["risk_high"]),
    )
    fig.update_layout(
        title=f"Top Drifted Features — {sel_run['period_label']} ({len(df)} shown)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        xaxis_title="Statistical Drift Strength (-log10 p-value; higher = stronger drift)",
        yaxis_title="",
        height=max(260, 32 * len(df) + 96),
        margin=dict(l=16, r=82, t=62, b=28),
        font=dict(family="Inter, sans-serif", color=PALETTE["text_primary"]),
        xaxis=dict(gridcolor=PALETTE["border"], range=[0, max_sev * 1.28]),
    )
    return fig


def render_monitoring_status_banner_html(sel_run: dict[str, Any]) -> str:
    st_val = str(sel_run.get("status", "OK")).upper()
    reasons = " · ".join(sel_run.get("trigger_reasons", []))
    if st_val == "RETRAIN_REQUIRED":
        cls, icon, color, title = "retrain", "alert_octagon", PALETTE["risk_high"], f"Retraining Triggered — {sel_run['period_label']}"
    elif st_val == "WARNING":
        cls, icon, color, title = "warning", "alert_triangle", PALETTE["risk_med"], f"Moderate Drift Warning — {sel_run['period_label']}"
    else:
        cls, icon, color, title = "ok", "check_circle", PALETTE["risk_low"], f"Healthy Production Baseline — {sel_run['period_label']}"
    return f"""
    <div class="status-banner {cls}">
        {svg_icon(icon, 22, color)}
        <div>
            <div class="status-banner-title">{_esc(title)}</div>
            <p class="status-banner-body">{_esc(reasons)}</p>
        </div>
    </div>
    """
