"""Module 6 & 7 — Digital Bank Retention Workbench (Executive Light Banking UI).

Lightweight Streamlit frontend deployed to Streamlit Community Cloud or run locally
via Docker Compose, communicating over HTTP with the FastAPI + Evidently backend.

Run locally:
    streamlit run mlops/ui/app.py
"""

from __future__ import annotations

import html
import os
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

_UI_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _UI_DIR.parents[1]
for _p in (str(_REPO_ROOT), str(_UI_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from mlops.ui.components import (
        build_monitoring_charts,
        build_portfolio_charts,
        build_risk_gauge,
        build_top_drifted_features_chart,
        render_app_header_html,
        render_customer_profile_strip_html,
        render_delta_banner_html,
        render_kpi_card_html,
        render_monitoring_status_banner_html,
        render_persona_card_html,
        render_prediction_card_html,
    )
    from mlops.ui.theme import get_global_css
except ImportError:
    from components import (
        build_monitoring_charts,
        build_portfolio_charts,
        build_risk_gauge,
        build_top_drifted_features_chart,
        render_app_header_html,
        render_customer_profile_strip_html,
        render_delta_banner_html,
        render_kpi_card_html,
        render_monitoring_status_banner_html,
        render_persona_card_html,
        render_prediction_card_html,
    )
    from theme import get_global_css


st.set_page_config(
    page_title="Digital Bank — Retention Workbench",
    page_icon=":material/account_balance:",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(get_global_css(), unsafe_allow_html=True)


def _get_default_api_url() -> str:
    env_url = os.getenv("API_URL")
    if env_url:
        return env_url.rstrip("/")
    try:
        secret_url = st.secrets.get("API_URL")
        if secret_url:
            return str(secret_url).rstrip("/")
    except Exception:
        pass
    return "http://localhost:7860"


def _clean_record(row: dict[str, Any]) -> dict[str, Any]:
    return {k: (None if pd.isna(v) else v) for k, v in row.items()}


@st.cache_data(ttl=30)
def fetch_json(url: str) -> dict[str, Any]:
    # Generous 90s timeout handles Render / cloud free-tier cold wake-up after idle sleep
    resp = requests.get(url, timeout=90)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=300)
def fetch_sample_monitoring_csv(api_base: str) -> bytes | None:
    try:
        resp = requests.get(f"{api_base}/monitoring/sample-batch", timeout=60)
        return resp.content if resp.ok else None
    except Exception:
        return None


def post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    resp = requests.post(url, json=payload, timeout=90)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=120)
def load_scored_portfolio(api_base: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, dict[str, Any]]]:
    """Fetch 150 sample customers and passively score them (log_predictions=false) for instant UX."""
    sample_resp = requests.get(f"{api_base}/customers/sample?limit=200", timeout=90)
    sample_resp.raise_for_status()
    raw_customers = sample_resp.json().get("customers", [])
    sample_df = pd.DataFrame(raw_customers)
    if sample_df.empty:
        return sample_df, pd.DataFrame(), {}

    batch_resp = requests.post(
        f"{api_base}/predict/batch?log_predictions=false",
        json={"customers": [_clean_record(r) for r in raw_customers]},
        timeout=90,
    )
    batch_resp.raise_for_status()
    preds = batch_resp.json().get("predictions", [])
    preds_by_cid = {int(p["customer_id"]): p for p in preds if p.get("customer_id") is not None}

    pred_df = pd.DataFrame(preds)
    merged_df = sample_df.merge(
        pred_df[["customer_id", "churn_probability", "predicted_churn", "risk_tier", "segment_id", "persona_name", "recommended_action"]],
        on="customer_id",
        how="left",
    )
    merged_df = merged_df.sort_values("churn_probability", ascending=False).reset_index(drop=True)
    return sample_df, merged_df, preds_by_cid


def _init_whatif_state(cid: int, base_row: dict[str, Any], force: bool = False) -> None:
    if force or st.session_state.get("whatif_cid") != cid:
        st.session_state["whatif_cid"] = cid
        st.session_state["whatif_result"] = None
        st.session_state["whatif_preset_label"] = None
        st.session_state["wf_active"] = int(base_row["active_member"])
        st.session_state["wf_products"] = int(base_row["products_number"])
        st.session_state["wf_device_os"] = str(base_row.get("device_os", "Android"))
        st.session_state["wf_tx12"] = int(base_row["tx_count_12m"])
        st.session_state["wf_txq4"] = int(base_row["tx_count_q4"])
        st.session_state["wf_recency"] = float(base_row["recency_days"])
        st.session_state["wf_net_spend"] = float(base_row["net_spending"])
        st.session_state["wf_mob_share"] = float(base_row["mobile_app_tx_share"])
        st.session_state["wf_logins12"] = int(base_row["app_logins_12m"])
        st.session_state["wf_loginsq4"] = int(base_row["app_logins_q4"])
        st.session_state["wf_tickets12"] = int(base_row["ticket_count_12m"])
        st.session_state["wf_open_esc"] = int(base_row["open_or_escalated_tickets_12m"])


def _build_whatif_payload(base_row: dict[str, Any]) -> dict[str, Any]:
    tx12 = int(st.session_state["wf_tx12"])
    txq4 = min(int(st.session_state["wf_txq4"]), tx12)
    txq1q3 = max(0, tx12 - txq4)
    logins12 = int(st.session_state["wf_logins12"])
    loginsq4 = min(int(st.session_state["wf_loginsq4"]), logins12)
    elig = max(1, int(base_row.get("eligible_months_2025", 12)))
    net_spend = float(st.session_state["wf_net_spend"])
    refund_amt = float(base_row.get("total_refund_amount", 0.0) or 0.0)
    gross_purchase = max(0.0, net_spend - refund_amt)
    mob_share = float(st.session_state["wf_mob_share"])

    web_share = float(base_row.get("internet_banking_tx_share", 0.0) or 0.0)
    atm_share = float(base_row.get("atm_tx_share", 0.0) or 0.0)
    branch_share = float(base_row.get("branch_tx_share", 0.0) or 0.0)
    remaining = max(0.0, 1.0 - mob_share)
    other_sum = web_share + atm_share + branch_share
    if other_sum > remaining and other_sum > 0:
        scale = remaining / other_sum
        web_share *= scale
        atm_share *= scale
        branch_share *= scale

    tickets12 = int(st.session_state["wf_tickets12"])
    open_esc = min(int(st.session_state["wf_open_esc"]), tickets12)
    sess_avg = None if logins12 == 0 else (base_row.get("avg_session_duration_sec_mean") or 190.3)
    res_avg = None if tickets12 == 0 else base_row.get("avg_resolution_hours")

    return {
        "customer_id": int(base_row["customer_id"]),
        "credit_score": int(base_row["credit_score"]),
        "country": str(base_row["country"]),
        "gender": str(base_row["gender"]),
        "age": int(base_row["age"]),
        "tenure": int(base_row["tenure"]),
        "balance": float(base_row["balance"]),
        "products_number": int(st.session_state["wf_products"]),
        "credit_card": int(base_row["credit_card"]),
        "active_member": int(st.session_state["wf_active"]),
        "estimated_salary": float(base_row["estimated_salary"]),
        "branch_region": str(base_row["branch_region"]),
        "device_os": str(st.session_state["wf_device_os"]),
        "eligible_months_2025": elig,
        "recency_days": float(st.session_state["wf_recency"]),
        "tx_count_12m": tx12,
        "tx_count_q4": txq4,
        "tx_count_q1q3": txq1q3,
        "tx_monthly_avg": round(tx12 / elig, 2),
        "gross_purchase_amount": round(gross_purchase, 2),
        "total_refund_amount": round(refund_amt, 2),
        "net_spending": round(net_spend, 2),
        "refund_count_12m": int(base_row.get("refund_count_12m", 0) or 0),
        "total_deposit_inflow": float(base_row.get("total_deposit_inflow", 0.0) or 0.0),
        "mobile_app_tx_share": round(mob_share, 4),
        "internet_banking_tx_share": round(web_share, 4),
        "atm_tx_share": round(atm_share, 4),
        "branch_tx_share": round(branch_share, 4),
        "app_logins_12m": logins12,
        "app_logins_q4": loginsq4,
        "app_logins_monthly_avg": round(min(200.0, logins12 / elig), 2),
        "failed_logins_12m": int(base_row.get("failed_logins_12m", 0) or 0),
        "avg_session_duration_sec_mean": sess_avg,
        "ticket_count_12m": tickets12,
        "open_or_escalated_tickets_12m": open_esc,
        "avg_resolution_hours": res_avg,
    }


# ======================================================================
# SIDEBAR — Connection, Environment & Quick Snapshot
# ======================================================================
st.sidebar.markdown("### Digital Bank Analytics")
st.sidebar.caption("Business Analytics · Modules 6 & 7")

with st.sidebar.expander("Quick Guide: How to Read", icon=":material/menu_book:", expanded=False):
    st.markdown(
        """
        **3 Questions This App Answers**
        1. **Tab 1 (Lookup & What-If):** Is this customer likely to leave, why (`+` raises risk, `-` lowers risk), and how sensitive is the score to changes?
        2. **Tab 2 (Segment & Portfolio):** Which behavioral group (`C0`–`C2`) and high-balance accounts should retention teams call first?
        3. **Tab 3 & 4 (Monitor & Governance):** Has customer behavior drifted from training data, and is retraining required?

        **Color Rules**
        - **Green (`Low` / `OK`):** Healthy
        - **Amber (`Medium` / `WARNING`):** Monitor closely
        - **Red (`High` / `RETRAIN`):** Action needed

        **Key Numbers**
        - **Cutoff `28%`:** Flagged `Churn` at `>= 28%` (`High` above `65%`).
        - **Expected Loss:** `Balance × Churn Prob`.
        - **Drift Alerts:** Warning `>= 25%`, Retrain `>= 40%`.
        """
    )

with st.sidebar.expander("API Connection Settings", expanded=False):
    api_url = st.text_input(
        "FastAPI Backend Endpoint",
        value=_get_default_api_url(),
        help="Local: http://localhost:7860 | Production: Render URL (https://<service>.onrender.com)",
    ).rstrip("/")

if st.sidebar.button("Refresh Live Data", icon=":material/refresh:", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

try:
    health = fetch_json(f"{api_url}/health")
    manifest = fetch_json(f"{api_url}/manifest")
    sample_df, portfolio_df, preds_by_cid = load_scored_portfolio(api_url)
except Exception as exc:
    st.sidebar.error(f"Backend unreachable: {exc}")
    st.error(
        f"Cannot connect to FastAPI backend at `{api_url}`.\n\n"
        "If deployed on Render Free Tier, wait ~45–60 seconds for cold wake-up and click **Refresh Live Data**.\n\n"
        "Or start locally with:\n"
        "`docker compose -f mlops/deploy/docker-compose.yml up` or "
        "`uvicorn mlops.api.main:app --host 0.0.0.0 --port 7860`"
    )
    st.stop()

st.sidebar.divider()
st.sidebar.markdown("**Production Telemetry**")
st.sidebar.markdown(
    f"""
    - **Stage:** `{health['stage']}`
    - **Test ROC-AUC:** `{health['baseline_metrics'].get('roc_auc', 0):.4f}`
    - **Test F1 (@{health['decision_threshold']:.2f}):** `{health['baseline_metrics'].get('f1', 0):.4f}`
    - **Live API Calls Logged:** `{health['live_predictions_logged']}`
    - **Monitoring Runs:** `{health['monitoring_runs_count']}`
    """
)
st.sidebar.divider()
st.sidebar.caption(
    "Disclosure: 2025 behavioral records are backward-conditioned under a hypothetical Q1 2026 forecast horizon."
)

# ======================================================================
# EXECUTIVE HEADER & NAVIGATION TABS
# ======================================================================
st.markdown(render_app_header_html(health), unsafe_allow_html=True)

tab_lookup, tab_portfolio, tab_monitoring, tab_governance = st.tabs(
    [
        ":material/person_search: Customer Lookup & What-If",
        ":material/groups: Segment Strategy & Portfolio",
        ":material/monitoring: Drift & Performance Monitor",
        ":material/policy: Model Card & Governance",
    ]
)

# ======================================================================
# TAB 1: BANK-STAFF CUSTOMER LOOKUP & WHAT-IF SIMULATOR
# ======================================================================
with tab_lookup:
    f1, f2, f3, f4 = st.columns([1.1, 1.0, 1.3, 2.2])
    with f1:
        risk_filter = st.selectbox("Risk Tier", ["All", "High", "Medium", "Low"], index=0)
    with f2:
        country_filter = st.selectbox("Market", ["All", "France", "Germany", "Spain"], index=0)
    with f3:
        persona_names = ["All"] + [info["persona_name"] for info in manifest["segments"].values()]
        persona_filter = st.selectbox("Customer Persona", persona_names, index=0)

    filtered = portfolio_df.copy()
    if risk_filter != "All":
        filtered = filtered.loc[filtered["risk_tier"] == risk_filter]
    if country_filter != "All":
        filtered = filtered.loc[filtered["country"] == country_filter]
    if persona_filter != "All":
        filtered = filtered.loc[filtered["persona_name"] == persona_filter]

    if filtered.empty:
        st.warning("No sample customers match the current filter combination. Clear a filter to view accounts.")
    else:
        cust_ids = filtered["customer_id"].astype(int).tolist()
        label_map = {
            int(r["customer_id"]): (
                f"#{int(r['customer_id'])} · {r['risk_tier']} ({r['churn_probability']*100:.1f}%) · "
                f"{r['country']}, €{float(r['balance']):,.0f}"
            )
            for _, r in filtered.iterrows()
        }
        with f4:
            selected_cid = st.selectbox(
                f"Select Customer Account ({len(cust_ids)} matching, sorted by risk)",
                options=cust_ids,
                format_func=lambda cid: label_map[cid],
            )

        base_row = _clean_record(sample_df.loc[sample_df["customer_id"] == selected_cid].iloc[0].to_dict())
        orig_pred = preds_by_cid[selected_cid]
        _init_whatif_state(selected_cid, base_row)

        # Immediate Customer Snapshot Strip + Live Risk Hero Assessment
        st.markdown(render_customer_profile_strip_html(base_row), unsafe_allow_html=True)

        hero_left, hero_right = st.columns([1.05, 1.65], gap="medium")
        with hero_left:
            with st.container(border=True):
                st.plotly_chart(
                    build_risk_gauge(orig_pred["churn_probability"], orig_pred["decision_threshold"], "Current Churn Risk"),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
                m1, m2 = st.columns(2)
                m1.metric("Decision Cutoff", f"{orig_pred['decision_threshold']*100:.0f}%")
                m2.metric("Model Verdict", "Churn" if orig_pred["predicted_churn"] == 1 else "Retain")
        with hero_right:
            st.markdown(render_prediction_card_html(orig_pred, "Baseline Customer Assessment"), unsafe_allow_html=True)

        # Interactive What-If Retention Intervention Simulator
        st.markdown("#### What-If Retention Intervention Simulator")
        st.caption(
            "Model-sensitivity simulation (correlation, not causal guarantee): shifting features shows how "
            "LightGBM and K-Means respond to correlated patterns observed in the 2025 dataset, and logs each simulation to SQLite telemetry."
        )

        p1, p2, p3, p4 = st.columns(4)
        preset_triggered = False
        if p1.button("Re-activate Account", icon=":material/verified_user:", use_container_width=True):
            st.session_state["wf_active"] = 1
            st.session_state["wf_recency"] = min(float(st.session_state["wf_recency"]), 7.0)
            st.session_state["whatif_preset_label"] = "Re-activate Account"
            preset_triggered = True
        if p2.button("Optimize to 2 Products", icon=":material/inventory_2:", use_container_width=True):
            st.session_state["wf_products"] = 2
            st.session_state["whatif_preset_label"] = "Optimize to 2 Products"
            preset_triggered = True
        if p3.button("Boost Q4 Mobile Usage", icon=":material/smartphone:", use_container_width=True):
            if st.session_state["wf_device_os"] in ("Web Only", "Unknown"):
                st.session_state["wf_device_os"] = "iOS"
            st.session_state["wf_logins12"] = max(int(st.session_state["wf_logins12"]), 110)
            st.session_state["wf_loginsq4"] = max(int(st.session_state["wf_loginsq4"]), 34)
            st.session_state["wf_tx12"] = max(int(st.session_state["wf_tx12"]), 60)
            st.session_state["wf_txq4"] = max(int(st.session_state["wf_txq4"]), 18)
            st.session_state["wf_mob_share"] = max(float(st.session_state["wf_mob_share"]), 0.65)
            st.session_state["wf_recency"] = min(float(st.session_state["wf_recency"]), 5.0)
            st.session_state["whatif_preset_label"] = "Boost Q4 Mobile Usage"
            preset_triggered = True
        if p4.button("Reset to Baseline", icon=":material/restart_alt:", use_container_width=True):
            _init_whatif_state(selected_cid, base_row, force=True)
            st.rerun()

        if preset_triggered:
            try:
                with st.spinner("Running What-If intervention via POST /predict..."):
                    sim_payload = _build_whatif_payload(base_row)
                    st.session_state["whatif_result"] = post_json(f"{api_url}/predict", sim_payload)
                fetch_json.clear()
                st.rerun()
            except Exception as exc:
                st.error(f"What-If simulation failed: {exc}")

        with st.expander("Customize Individual Behavioral & Account Parameters", expanded=False):
            os_choices = ["Android", "iOS", "Web Only", "Unknown"]
            with st.form("whatif_manual_form"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown("**Account & Platform**")
                    st.selectbox(
                        "Active Member Status",
                        [0, 1],
                        key="wf_active",
                        format_func=lambda x: "Active (1)" if x == 1 else "Inactive (0)",
                    )
                    st.selectbox("Number of Bank Products", [1, 2, 3, 4], key="wf_products")
                    cur_os = st.session_state["wf_device_os"]
                    if cur_os not in os_choices:
                        st.session_state["wf_device_os"] = "Unknown"
                    st.selectbox("Device Platform", os_choices, key="wf_device_os")
                with c2:
                    st.markdown("**Transactions & Spending**")
                    st.number_input("Transactions (12M)", min_value=0, max_value=500, key="wf_tx12")
                    st.number_input("Transactions (Q4)", min_value=0, max_value=200, key="wf_txq4")
                    st.number_input("Recency (Days Since Last Tx)", min_value=0.0, max_value=365.0, step=1.0, key="wf_recency")
                    st.number_input("Net Spending (EUR)", min_value=0.0, max_value=50000.0, step=50.0, key="wf_net_spend")
                with c3:
                    st.markdown("**Digital App & Support**")
                    st.slider("Mobile App Tx Share", min_value=0.0, max_value=1.0, step=0.01, key="wf_mob_share")
                    st.number_input("App Logins (12M)", min_value=0, max_value=2400, key="wf_logins12")
                    st.number_input("App Logins (Q4)", min_value=0, max_value=600, key="wf_loginsq4")
                    st.number_input("Support Tickets (12M)", min_value=0, max_value=50, key="wf_tickets12")
                    st.number_input("Open / Escalated Tickets", min_value=0, max_value=50, key="wf_open_esc")

                run_manual = st.form_submit_button(
                    "Run Custom What-If Simulation",
                    icon=":material/play_arrow:",
                    type="primary",
                    use_container_width=True,
                )

            if run_manual:
                try:
                    with st.spinner("Scoring simulated customer profile via POST /predict..."):
                        st.session_state["whatif_preset_label"] = "Custom Parameter Adjustment"
                        st.session_state["whatif_result"] = post_json(f"{api_url}/predict", _build_whatif_payload(base_row))
                    fetch_json.clear()
                    st.rerun()
                except Exception as exc:
                    st.error(f"Custom What-If simulation failed: {exc}")

        sim_res = st.session_state.get("whatif_result")
        if sim_res is not None:
            st.markdown(render_delta_banner_html(orig_pred, sim_res), unsafe_allow_html=True)
            s_left, s_right = st.columns([1.05, 1.65], gap="medium")
            with s_left:
                with st.container(border=True):
                    st.plotly_chart(
                        build_risk_gauge(sim_res["churn_probability"], sim_res["decision_threshold"], "Simulated Risk Score"),
                        use_container_width=True,
                        config={"displayModeBar": False},
                    )
            with s_right:
                scenario_name = st.session_state.get("whatif_preset_label") or "Simulated Scenario"
                st.markdown(render_prediction_card_html(sim_res, f"Simulated Outcome · {scenario_name}"), unsafe_allow_html=True)

# ======================================================================
# TAB 2: SEGMENT PERSONAS & PORTFOLIO RETENTION STRATEGY
# ======================================================================
with tab_portfolio:
    total_n = len(portfolio_df)
    high_df = portfolio_df.loc[portfolio_df["risk_tier"] == "High"]
    churn_df = portfolio_df.loc[portfolio_df["predicted_churn"] == 1]
    bal_at_risk = float(churn_df["balance"].sum())
    avg_prob = float(portfolio_df["churn_probability"].mean())

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        render_kpi_card_html("Lookup Portfolio", f"{total_n}", "3-segment bank lookup sample", "navy", "users"),
        unsafe_allow_html=True,
    )
    k2.markdown(
        render_kpi_card_html("High-Risk Accounts", f"{len(high_df)}", f"{len(high_df)/max(total_n,1)*100:.1f}% above 65% probability", "crimson", "alert_octagon"),
        unsafe_allow_html=True,
    )
    k3.markdown(
        render_kpi_card_html("Churn-Flagged Balance", f"€{bal_at_risk/1e6:.2f}M", f"Gross EUR across {len(churn_df)} flagged accounts", "amber", "euro"),
        unsafe_allow_html=True,
    )
    k4.markdown(
        render_kpi_card_html("Mean Churn Risk", f"{avg_prob*100:.1f}%", f"Decision threshold: {health['decision_threshold']*100:.0f}%", "teal", "activity"),
        unsafe_allow_html=True,
    )

    st.markdown("#### Behavioral Customer Personas (K-Means, k = 3)")
    p_cols = st.columns(len(manifest["segments"]))
    for col_box, (cid, info) in zip(p_cols, manifest["segments"].items()):
        sub = portfolio_df.loc[portfolio_df["segment_id"] == int(cid)]
        seg_avg = float(sub["churn_probability"].mean()) if not sub.empty else 0.0
        seg_risk_bal = float(sub.loc[sub["predicted_churn"] == 1, "balance"].sum()) if not sub.empty else 0.0
        col_box.markdown(
            render_persona_card_html(cid, info, len(sub), seg_avg, seg_risk_bal),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    fig_tier, fig_scat = build_portfolio_charts(portfolio_df, float(health["decision_threshold"]))
    ch1, ch2 = st.columns(2, gap="medium")
    with ch1:
        with st.container(border=True):
            st.plotly_chart(fig_tier, use_container_width=True, config={"displayModeBar": False})
    with ch2:
        with st.container(border=True):
            st.plotly_chart(fig_scat, use_container_width=True, config={"displayModeBar": False})

    # Priority Retention Call List
    st.markdown("#### Priority Retention Call List (Highest Risk x Deposit Exposure)")
    call_df = portfolio_df.loc[portfolio_df["predicted_churn"] == 1].copy()
    call_df["expected_loss_eur"] = (call_df["balance"] * call_df["churn_probability"]).round(0)
    call_df["churn_prob_pct"] = (call_df["churn_probability"] * 100).round(1)
    call_df = call_df.sort_values(["expected_loss_eur", "churn_probability"], ascending=False).head(15)

    display_call = call_df[
        ["customer_id", "country", "age", "balance", "churn_prob_pct", "risk_tier", "persona_name", "expected_loss_eur", "recommended_action"]
    ].rename(
        columns={
            "customer_id": "Customer ID",
            "country": "Market",
            "age": "Age",
            "balance": "Balance (EUR)",
            "churn_prob_pct": "Churn Prob (%)",
            "risk_tier": "Risk Tier",
            "persona_name": "Persona",
            "expected_loss_eur": "Expected Loss (Bal x Prob, EUR)",
            "recommended_action": "Recommended Action",
        }
    )
    st.dataframe(display_call, use_container_width=True, hide_index=True)

    c_dl, c_up = st.columns([1, 2], gap="medium")
    with c_dl:
        st.download_button(
            "Export Call List CSV",
            data=display_call.to_csv(index=False).encode("utf-8"),
            file_name="priority_retention_call_list.csv",
            mime="text/csv",
            icon=":material/download:",
            use_container_width=True,
        )

    st.divider()
    st.markdown("#### Batch CSV Scoring (`POST /predict/batch-csv`)")
    b1, b2 = st.columns([2.2, 1.0])
    with b1:
        batch_csv = st.file_uploader(
            "Upload a customer CSV (up to 500 rows with v1.0-clean columns)",
            type=["csv"],
            key="batch_csv_upload",
        )
    with b2:
        st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
        score_csv_clicked = st.button(
            "Score Uploaded CSV",
            icon=":material/upload_file:",
            disabled=batch_csv is None,
            type="primary",
            use_container_width=True,
            key="btn_score_csv",
        )
    if score_csv_clicked and batch_csv is not None:
        try:
            with st.spinner("Scoring uploaded CSV via POST /predict/batch-csv..."):
                r = requests.post(
                    f"{api_url}/predict/batch-csv",
                    files={"file": (batch_csv.name, batch_csv.getvalue(), "text/csv")},
                    timeout=90,
                )
            if r.ok:
                res = r.json()
                pred_out = pd.DataFrame(res["predictions"])
                fetch_json.clear()
                st.success(f"Scored {res['count']} accounts and logged telemetry to SQLite.")
                st.dataframe(pd.DataFrame(res["segment_summary"]), use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Scored Predictions CSV",
                    data=pred_out.to_csv(index=False).encode("utf-8"),
                    file_name="scored_customers.csv",
                    mime="text/csv",
                    icon=":material/download:",
                )
            else:
                st.error(f"Batch scoring failed ({r.status_code}): {r.text}")
        except Exception as exc:
            st.error(f"Batch scoring request failed: {exc}")

# ======================================================================
# TAB 3: MODEL MONITORING & DRIFT ALERTS (MODULE 7)
# ======================================================================
with tab_monitoring:
    try:
        mon = fetch_json(f"{api_url}/monitoring/summary")
    except Exception as exc:
        st.error(f"Could not fetch monitoring summary from API: {exc}")
        mon = {"runs": [], "monitoring_thresholds": manifest["monitoring_thresholds"], "baseline_metrics": manifest["churn_config"]["baseline_metrics"]}
    runs = mon.get("runs", [])
    th = mon["monitoring_thresholds"]
    base_m = mon["baseline_metrics"]
    latest_run = runs[-1] if runs else None

    if latest_run is not None:
        st.markdown(render_monitoring_status_banner_html(latest_run), unsafe_allow_html=True)

    latest_status = mon.get("latest_status", "NO_RUNS")
    st_tone = "teal" if latest_status == "OK" else ("amber" if latest_status == "WARNING" else "crimson")
    latest_drift_pct = f"{latest_run['drift_share']*100:.1f}%" if latest_run else "—"
    latest_drift_sub = (
        f"{latest_run['drifted_columns_count']} of {latest_run['total_columns']} features drifted"
        if latest_run
        else "No runs available"
    )

    mk1, mk2, mk3, mk4 = st.columns(4)
    mk1.markdown(
        render_kpi_card_html("Latest Monitor Status", latest_status.replace("_", " "), f"Run ID: {mon.get('latest_run_id', '—')}", st_tone, "shield_check" if latest_status == "OK" else "alert_octagon"),
        unsafe_allow_html=True,
    )
    mk2.markdown(
        render_kpi_card_html("Latest Feature Drift", latest_drift_pct, latest_drift_sub, st_tone, "activity"),
        unsafe_allow_html=True,
    )
    mk3.markdown(
        render_kpi_card_html("Baseline ROC-AUC", f"{base_m.get('roc_auc', 0):.4f}", f"Baseline F1: {base_m.get('f1', 0):.4f} (n=2,000)", "navy", "target"),
        unsafe_allow_html=True,
    )
    mk4.markdown(
        render_kpi_card_html("Live API Telemetry", f"{mon.get('live_predictions_logged', 0):,}", f"Min {th['min_samples']} calls for live drift check", "navy", "users"),
        unsafe_allow_html=True,
    )

    if runs:
        runs_df = pd.DataFrame(runs)
        runs_df["drift_pct"] = (runs_df["drift_share"] * 100).round(1)
        fig_d, fig_p = build_monitoring_charts(runs_df, th, base_m)

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        mc1, mc2 = st.columns(2, gap="medium")
        with mc1:
            with st.container(border=True):
                st.plotly_chart(fig_d, use_container_width=True, config={"displayModeBar": False})
        with mc2:
            with st.container(border=True):
                st.plotly_chart(fig_p, use_container_width=True, config={"displayModeBar": False})

        st.markdown("#### Run Inspector & Drifted Feature Diagnostics")
        selected_run_id = st.selectbox(
            "Select Monitoring Run",
            options=runs_df["run_id"].tolist()[::-1],
            format_func=lambda rid: (
                f"{runs_df.loc[runs_df['run_id'] == rid, 'period_label'].iloc[0]} · "
                f"[{runs_df.loc[runs_df['run_id'] == rid, 'status'].iloc[0]}] · "
                f"source={runs_df.loc[runs_df['run_id'] == rid, 'source'].iloc[0]}"
            ),
        )
        sel_run = next(r for r in runs if r["run_id"] == selected_run_id)
        if sel_run["run_id"] != latest_run["run_id"]:
            st.markdown(render_monitoring_status_banner_html(sel_run), unsafe_allow_html=True)

        insp_left, insp_right = st.columns([1.15, 1.15], gap="medium")
        with insp_left:
            fig_top = build_top_drifted_features_chart(sel_run)
            with st.container(border=True):
                if fig_top is not None:
                    st.plotly_chart(fig_top, use_container_width=True, config={"displayModeBar": False})
                else:
                    st.info("Zero features crossed statistical drift thresholds in this monitoring period.")
        with insp_right:
            with st.container(border=True):
                st.markdown("**Monitoring Run Ledger**")
                disp_cols = ["period_label", "drift_pct", "roc_auc", "f1", "status"]
                st.dataframe(
                    runs_df[disp_cols].rename(
                        columns={
                            "period_label": "Period",
                            "drift_pct": "Drift %",
                            "roc_auc": "AUC",
                            "f1": "F1",
                            "status": "Status",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

        if st.checkbox("Open Full Interactive Evidently 0.7.x HTML Report Inline", value=False):
            try:
                with st.spinner("Fetching standalone Evidently HTML report..."):
                    rep_resp = requests.get(f"{api_url}/monitoring/report/{selected_run_id}", timeout=60)
                if rep_resp.ok:
                    st.download_button(
                        "Download Evidently HTML Report",
                        data=rep_resp.text.encode("utf-8"),
                        file_name=f"{selected_run_id}_evidently_report.html",
                        mime="text/html",
                        icon=":material/download:",
                    )
                    components.html(rep_resp.text, height=820, scrolling=True)
                else:
                    st.warning("Could not load HTML report for this run.")
            except Exception as exc:
                st.error(f"Failed to fetch Evidently HTML report: {exc}")

    st.divider()
    st.markdown("#### Live Drift Evaluation Controls")
    ev1, ev2 = st.columns([1.0, 1.8], gap="medium")

    with ev1:
        with st.container(border=True):
            logged_n = int(mon.get("live_predictions_logged", 0))
            min_s = int(th["min_samples"])
            st.markdown("**1. Evaluate Live API Traffic**")
            st.caption(f"Accumulated `/predict` & `/predict/batch` logs: **{logged_n} / {min_s}** minimum samples.")
            st.progress(min(1.0, logged_n / max(min_s, 1)))
            if st.button(
                "Run Live Traffic Drift Check",
                icon=":material/sensors:",
                disabled=logged_n < min_s,
                use_container_width=True,
            ):
                try:
                    with st.spinner("Running Evidently drift check on SQLite prediction logs..."):
                        r_live = requests.post(f"{api_url}/monitoring/evaluate-live", timeout=90)
                    if r_live.ok:
                        res_live = r_live.json()
                        st.success(f"Run `{res_live['run_id']}` -> **{res_live['status']}** ({res_live['drift_share']*100:.1f}% drift)")
                        st.cache_data.clear()
                        st.rerun()
                    else:
                        st.error(f"Live evaluation failed ({r_live.status_code}): {r_live.text}")
                except Exception as exc:
                    st.error(f"Live evaluation request failed: {exc}")

            sample_csv_bytes = fetch_sample_monitoring_csv(api_url)
            if sample_csv_bytes is not None:
                st.download_button(
                    "Download Sample Drifted Batch CSV",
                    data=sample_csv_bytes,
                    file_name="sample_monitoring_batch.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    use_container_width=True,
                )

    with ev2:
        with st.container(border=True):
            st.markdown("**2. Upload New Production CSV Batch (`POST /monitoring/evaluate-batch`)**")
            u1, u2 = st.columns([1.6, 1.0])
            with u1:
                up_file = st.file_uploader(
                    "CSV with 35 v1.0-clean features (+ optional `churn` label)",
                    type=["csv"],
                    key="monitor_csv_upload",
                )
            with u2:
                period_name = st.text_input("Period Label", value="2026-04 (Uploaded Batch)")
                if st.button(
                    "Run Evidently Check",
                    icon=":material/analytics:",
                    type="primary",
                    disabled=up_file is None,
                    use_container_width=True,
                ):
                    try:
                        with st.spinner("Running Evidently drift & classification analysis..."):
                            files = {"file": (up_file.name, up_file.getvalue(), "text/csv")}
                            r = requests.post(
                                f"{api_url}/monitoring/evaluate-batch",
                                files=files,
                                data={"period_label": period_name},
                                timeout=90,
                            )
                        if r.ok:
                            res_run = r.json()
                            st.success(f"Completed `{res_run['run_id']}` -> **{res_run['status']}** ({res_run['drift_share']*100:.1f}% drift)")
                            st.cache_data.clear()
                            st.rerun()
                        else:
                            st.error(f"Evaluation failed ({r.status_code}): {r.text}")
                    except Exception as exc:
                        st.error(f"Evaluation request failed: {exc}")

# ======================================================================
# TAB 4: MODEL CARD & GOVERNANCE
# ======================================================================
with tab_governance:
    g1, g2 = st.columns(2, gap="medium")
    sel_model_esc = html.escape(str(health["selected_model"]))
    seg_model_esc = html.escape(str(health["segmentation_model"]))
    int_mode_esc = html.escape(str(manifest["integration_mode"]))
    with g1:
        st.markdown(
            f"""
            <div class="bank-card">
                <div class="bank-eyebrow">Module 5A &amp; 5B · Deployed Artifacts</div>
                <h3 class="bank-card-title" style="margin:0.2rem 0 0.65rem 0;">Production Model Card</h3>
                <div class="spec-grid">
                    <div class="spec-row"><span class="spec-key">Churn Classifier</span><span class="spec-val"><code>{sel_model_esc}</code> (<code>LightGBM_tuned</code>, uncalibrated — lowest Test Brier <code>0.0990</code>)</span></div>
                    <div class="spec-row"><span class="spec-key">Held-Out Test (n=2,000)</span><span class="spec-val"><code>ROC-AUC {base_m.get('roc_auc', 0):.4f}</code> · <code>Precision {base_m.get('precision', 0):.4f}</code> · <code>Recall {base_m.get('recall', 0):.4f}</code> · <code>F1 {base_m.get('f1', 0):.4f}</code></span></div>
                    <div class="spec-row"><span class="spec-key">Decision Cutoff</span><span class="spec-val"><code>{manifest['churn_config']['decision_threshold']:.2f}</code> (OOF F1-optimal; Top-10% lift <code>4.10x</code>)</span></div>
                    <div class="spec-row"><span class="spec-key">Segmentation Model</span><span class="spec-val"><code>{seg_model_esc}</code> (6 behavioral features derived from 35 canonical inputs; <code>Silhouette 0.243</code>, <code>Stability 0.966</code>)</span></div>
                    <div class="spec-row"><span class="spec-key">Integration Mode</span><span class="spec-val"><code>{int_mode_esc}</code> decoupled pipelines governed by <code>models/model_manifest.json</code></span></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with g2:
        st.markdown(
            f"""
            <div class="bank-card">
                <div class="bank-eyebrow">Module 7 · Operational SLA</div>
                <h3 class="bank-card-title" style="margin:0.2rem 0 0.65rem 0;">Automated Retraining Trigger Policy</h3>
                <div class="spec-grid">
                    <div class="spec-row"><span class="spec-key">Minimum Batch Guard</span><span class="spec-val"><code>&gt;= {th['min_samples']}</code> rows required before evaluating drift triggers.</span></div>
                    <div class="spec-row"><span class="spec-key">Moderate Data Drift</span><span class="spec-val"><code>&gt;= {th['data_drift_share_warning']*100:.0f}%</code> features drifted &rarr; <strong>WARNING</strong> (investigate shift).</span></div>
                    <div class="spec-row"><span class="spec-key">Severe Data Drift</span><span class="spec-val"><code>&gt;= {th['data_drift_share_retrain']*100:.0f}%</code> features drifted &rarr; <strong>RETRAIN REQUIRED</strong>.</span></div>
                    <div class="spec-row"><span class="spec-key">ROC-AUC Degradation</span><span class="spec-val">Drop <code>&gt;= {th['roc_auc_drop_retrain']:.2f}</code> vs baseline <code>{base_m.get('roc_auc', 0):.4f}</code> &rarr; <strong>RETRAIN REQUIRED</strong>.</span></div>
                    <div class="spec-row"><span class="spec-key">F1 Score Degradation</span><span class="spec-val">Drop <code>&gt;= {th['f1_drop_retrain']:.2f}</code> vs baseline <code>{base_m.get('f1', 0):.4f}</code> &rarr; <strong>RETRAIN REQUIRED</strong>.</span></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(
        "**Methodological Limitation (Backward-Conditioned Simulation):** Because the base Kaggle bank churn dataset "
        "provides a static `churn` indicator without verified event timestamps, 2025 behavioral histories were "
        "probabilistically generated under a hypothetical Q1 2026 forecast horizon. Metrics validate end-to-end "
        "pipeline engineering rigor and must not be claimed as verified live Q1 2026 customer outcomes."
    )
    with st.expander("Inspect Active models/model_manifest.json"):
        st.json(manifest)
