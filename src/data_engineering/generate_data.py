"""Phase 1 (Stage A): Pristine 4-table synthetic banking behavior generator.

Generates realistic, internally consistent 12-month behavioral tables conditioned
on the untouched Kaggle base dataset (data/raw/Bank Customer Churn Prediction.csv):
  1. customer_metadata_pristine.csv
  2. transactions_pristine.parquet
  3. monthly_app_usage_pristine.parquet
  4. support_tickets_pristine.csv

All outputs are written strictly to data/synthetic/pristine/ (gitignored benchmark truth)
along with data/synthetic/logs/generation_log.json.
"""

from __future__ import annotations

import calendar
from datetime import date, datetime, timezone
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from faker import Faker
import numpy as np
import pandas as pd

from src.data_engineering.config_loader import ensure_phase1_dirs, load_config


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_customer_metadata(
    customers: pd.DataFrame,
    cfg: dict[str, Any],
    rng: np.random.Generator,
    fake: Faker,
) -> pd.DataFrame:
    """Generate minimal business-relevant customer metadata aligned with tenure and country."""
    n = len(customers)
    obs_year = int(cfg["temporal"]["observation_start"][:4])
    tenure_zero_max = date.fromisoformat(cfg["temporal"]["tenure_zero_open_max"])

    open_dates: list[date] = []
    for tenure in customers["tenure"].to_numpy():
        t = int(tenure)
        if t == 0:
            start_d = date(obs_year, 1, 1)
            end_d = tenure_zero_max
        else:
            open_yr = obs_year - t
            start_d = date(open_yr, 1, 1)
            end_d = date(open_yr, 12, 31)
        open_dates.append(fake.date_between(start_date=start_d, end_date=end_d))

    regions_cfg = cfg["regions_by_country"]
    branch_regions = np.empty(n, dtype=object)
    for country, spec in regions_cfg.items():
        mask = (customers["country"] == country).to_numpy()
        cnt = int(mask.sum())
        if cnt > 0:
            branch_regions[mask] = rng.choice(spec["names"], size=cnt, p=spec["weights"])

    ages = customers["age"].to_numpy()
    active = customers["active_member"].to_numpy()
    device_os = np.empty(n, dtype=object)
    os_choices = np.array(["Android", "iOS", "Web Only"], dtype=object)

    for i in range(n):
        age = ages[i]
        act = active[i]
        if age < 35:
            probs = np.array([0.52, 0.44, 0.04])
        elif age <= 55:
            probs = np.array([0.48, 0.37, 0.15])
        else:
            probs = np.array([0.36, 0.24, 0.40])
        if act == 0:
            # Inactive customers skew slightly more toward Web Only
            shift = min(0.06, probs[0] * 0.12)
            probs = np.array([probs[0] - shift * 0.6, probs[1] - shift * 0.4, probs[2] + shift])
        probs = probs / probs.sum()
        device_os[i] = rng.choice(os_choices, p=probs)

    meta = pd.DataFrame(
        {
            "customer_id": customers["customer_id"].astype("int64").to_numpy(),
            "account_open_date": pd.to_datetime(open_dates),
            "branch_region": pd.Series(branch_regions, dtype="string"),
            "device_os": pd.Series(device_os, dtype="string"),
        }
    )
    return meta


def _build_customer_latents(
    customers: pd.DataFrame,
    metadata: pd.DataFrame,
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Create customer-level heterogeneous propensities and overlapping drift flags."""
    n = len(customers)
    gen_cfg = cfg["generation"]
    churn = customers["churn"].to_numpy()
    ages = customers["age"].to_numpy()
    device_os = metadata["device_os"].to_numpy()

    activity_mult = np.clip(rng.lognormal(mean=0.0, sigma=0.40, size=n), 0.25, 3.0)
    spend_mult = np.clip(rng.lognormal(mean=0.0, sigma=0.35, size=n), 0.35, 3.0)

    # Probabilistic backward-conditioned disengagement (overlapping between churn & non-churn)
    u = rng.random(n)
    churn_drift_flag = (churn == 1) & (u < gen_cfg["churn_disengagement_prob"])
    false_alarm_flag = (churn == 0) & (u < gen_cfg["non_churn_false_alarm_prob"])

    # Late-month multipliers (months 1..12) per customer
    drift_multipliers = np.ones((n, 12), dtype=np.float64)
    churn_means = np.array([0.91, 0.83, 0.75, 0.67])
    false_means = np.array([0.85, 0.78, 0.84, 0.91])
    for idx in np.where(churn_drift_flag)[0]:
        drift_multipliers[idx, 8:12] = np.clip(rng.normal(churn_means, 0.16), 0.25, 1.25)
    for idx in np.where(false_alarm_flag)[0]:
        drift_multipliers[idx, 8:12] = np.clip(rng.normal(false_means, 0.16), 0.30, 1.25)

    # Customer-specific 4-channel weights: [Mobile App, Internet Banking, ATM, Branch]
    channel_weights = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        age = ages[i]
        if device_os[i] == "Web Only":
            # Strictly 0% Mobile App; Internet Banking + ATM + Branch permitted
            alpha = np.array([4.2, 2.3, 2.2]) if age <= 55 else np.array([3.0, 2.6, 3.2])
            w3 = rng.dirichlet(alpha)
            channel_weights[i] = np.array([0.0, w3[0], w3[1], w3[2]])
        else:
            if age < 35:
                alpha = np.array([6.5, 2.0, 1.0, 0.5])
            elif age <= 55:
                alpha = np.array([4.5, 2.5, 1.5, 1.2])
            else:
                alpha = np.array([2.6, 2.5, 2.1, 2.2])
            channel_weights[i] = rng.dirichlet(alpha)

    return {
        "activity_mult": activity_mult,
        "spend_mult": spend_mult,
        "churn_drift_flag": churn_drift_flag,
        "false_alarm_flag": false_alarm_flag,
        "drift_multipliers": drift_multipliers,
        "channel_weights": channel_weights,
    }


def _build_eligible_month_grid(
    customers: pd.DataFrame,
    metadata: pd.DataFrame,
    latents: dict[str, np.ndarray],
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Create the exact customer x eligible-month panel with Markov dormancy states."""
    obs_year = int(cfg["temporal"]["observation_start"][:4])
    active = customers["active_member"].to_numpy()
    zero_bal = (customers["balance"] == 0.0).to_numpy()
    open_dates = metadata["account_open_date"].dt.date.to_numpy()
    customer_ids = customers["customer_id"].to_numpy()
    churn_drift = latents["churn_drift_flag"]
    false_alarm = latents["false_alarm_flag"]

    rows_cid: list[int] = []
    rows_cidx: list[int] = []
    rows_m: list[int] = []
    rows_month_str: list[str] = []
    rows_start_day: list[int] = []
    rows_end_day: list[int] = []
    rows_exposure: list[float] = []
    rows_dormant: list[bool] = []

    month_days = [calendar.monthrange(obs_year, m)[1] for m in range(1, 13)]
    month_strs = [f"{obs_year}-{m:02d}" for m in range(1, 13)]

    for i in range(len(customers)):
        od = open_dates[i]
        start_m = od.month if od.year == obs_year else 1
        base_enter_dormant = 0.03 if active[i] == 1 else 0.16
        if zero_bal[i]:
            base_enter_dormant += 0.04
        stay_dormant = 0.42 if active[i] == 0 else 0.28

        is_dormant = False
        for m in range(start_m, 13):
            total_days = month_days[m - 1]
            s_day = od.day if (od.year == obs_year and od.month == m) else 1
            active_days = total_days - s_day + 1
            exposure = active_days / total_days

            p_enter = base_enter_dormant
            if m >= 9 and churn_drift[i]:
                p_enter += 0.07 * (m - 8) / 4.0
            elif m >= 9 and false_alarm[i]:
                p_enter += 0.04

            # Opening month starts engaged so new accounts do not look immediately dormant
            if od.year == obs_year and m == start_m:
                is_dormant = False
            else:
                if is_dormant:
                    is_dormant = bool(rng.random() < stay_dormant)
                else:
                    is_dormant = bool(rng.random() < min(p_enter, 0.55))

            rows_cid.append(int(customer_ids[i]))
            rows_cidx.append(i)
            rows_m.append(m)
            rows_month_str.append(month_strs[m - 1])
            rows_start_day.append(s_day)
            rows_end_day.append(total_days)
            rows_exposure.append(exposure)
            rows_dormant.append(is_dormant)

    return pd.DataFrame(
        {
            "customer_id": np.array(rows_cid, dtype=np.int64),
            "cidx": np.array(rows_cidx, dtype=np.int32),
            "month_num": np.array(rows_m, dtype=np.int8),
            "month": pd.Series(rows_month_str, dtype="string"),
            "start_day": np.array(rows_start_day, dtype=np.int8),
            "end_day": np.array(rows_end_day, dtype=np.int8),
            "exposure": np.array(rows_exposure, dtype=np.float64),
            "is_dormant": np.array(rows_dormant, dtype=bool),
        }
    )


def generate_transactions(
    customers: pd.DataFrame,
    metadata: pd.DataFrame,
    panel: pd.DataFrame,
    latents: dict[str, np.ndarray],
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate transaction-level ledger with coherent channels, amounts, and linked refunds."""
    obs_year = int(cfg["temporal"]["observation_start"][:4])
    as_of_ts = pd.Timestamp(cfg["temporal"]["as_of_timestamp"])
    gen_cfg = cfg["generation"]
    seasonality = np.array(gen_cfg["monthly_seasonality"], dtype=np.float64)
    min_amt = float(gen_cfg["min_transaction_amount_eur"])
    max_amt = float(gen_cfg["max_transaction_amount_eur"])

    cidx = panel["cidx"].to_numpy()
    m_idx = panel["month_num"].to_numpy() - 1

    active = customers["active_member"].to_numpy()[cidx]
    products = customers["products_number"].to_numpy()[cidx]
    ccard = customers["credit_card"].to_numpy()[cidx]
    act_mult = latents["activity_mult"][cidx]
    drift_mult = latents["drift_multipliers"][cidx, m_idx]
    exposure = panel["exposure"].to_numpy()
    dormant = panel["is_dormant"].to_numpy()

    base_rate = np.where(active == 1, 5.2, 2.3)
    mu_tx = (
        base_rate
        * (1.0 + 0.14 * (products - 1))
        * np.where(ccard == 1, 1.10, 0.92)
        * act_mult
        * seasonality[m_idx]
        * drift_mult
        * exposure
    )
    mu_tx = np.where(dormant, 0.0, mu_tx)

    # Negative Binomial sampling via Gamma-Poisson mixture (vectorized & fast)
    n_disp = 4.0
    pos_mask = mu_tx > 0.0
    tx_counts = np.zeros(len(panel), dtype=np.int32)
    gamma_rates = rng.gamma(shape=n_disp, scale=mu_tx[pos_mask] / n_disp)
    tx_counts[pos_mask] = np.clip(rng.poisson(gamma_rates), 0, 60)

    total_base_tx = int(tx_counts.sum())

    # Expand panel rows to transaction rows
    exp_panel_idx = np.repeat(np.arange(len(panel), dtype=np.int32), tx_counts)
    tx_cidx = cidx[exp_panel_idx]
    tx_cid = customers["customer_id"].to_numpy()[tx_cidx]
    tx_month = panel["month_num"].to_numpy()[exp_panel_idx]
    tx_sday = panel["start_day"].to_numpy()[exp_panel_idx]
    tx_eday = panel["end_day"].to_numpy()[exp_panel_idx]

    # Sample channels vectorized using cumulative customer channel weights
    ch_names = np.array(["Mobile App", "Internet Banking", "ATM", "Branch"], dtype=object)
    cw = latents["channel_weights"][tx_cidx]
    cw_cdf = np.cumsum(cw, axis=1)
    cw_cdf[:, -1] = 1.0
    u_ch = rng.random(total_base_tx)[:, None]
    ch_code = (u_ch > cw_cdf).sum(axis=1)
    tx_channels = ch_names[ch_code]

    # Sample transaction_type conditionally on transaction_channel (atm_withdrawal strictly on ATM)
    tx_types = np.empty(total_base_tx, dtype=object)
    # 0: Mobile App
    m_mob = ch_code == 0
    tx_types[m_mob] = rng.choice(["purchase", "bill_payment", "transfer"], size=int(m_mob.sum()), p=[0.56, 0.22, 0.22])
    # 1: Internet Banking
    m_web = ch_code == 1
    tx_types[m_web] = rng.choice(["purchase", "bill_payment", "transfer"], size=int(m_web.sum()), p=[0.42, 0.30, 0.28])
    # 2: ATM (only place atm_withdrawal can occur -> 100% deterministic rule)
    m_atm = ch_code == 2
    tx_types[m_atm] = rng.choice(["atm_withdrawal", "deposit"], size=int(m_atm.sum()), p=[0.78, 0.22])
    # 3: Branch
    m_br = ch_code == 3
    tx_types[m_br] = rng.choice(["deposit", "transfer", "bill_payment", "purchase"], size=int(m_br.sum()), p=[0.38, 0.34, 0.20, 0.08])

    # Sample transaction timestamps bounded strictly within [max(month_start, open_date), month_end]
    day_span = (tx_eday - tx_sday + 1).astype(np.int32)
    tx_day = tx_sday + np.floor(rng.random(total_base_tx) * day_span).astype(np.int32)

    tx_hour = np.empty(total_base_tx, dtype=np.int32)
    # Branch: business hours 09..16
    tx_hour[m_br] = rng.integers(9, 17, size=int(m_br.sum()))
    # ATM: 07..22
    tx_hour[m_atm] = rng.integers(7, 23, size=int(m_atm.sum()))
    # Digital (Mobile App & Internet Banking): 24h weighted toward daytime/evening
    m_dig = m_mob | m_web
    dig_hour_probs = np.array(
        [0.01, 0.008, 0.006, 0.006, 0.008, 0.012, 0.025, 0.045,
         0.065, 0.070, 0.072, 0.073, 0.075, 0.070, 0.068, 0.066,
         0.068, 0.069, 0.065, 0.055, 0.036, 0.018, 0.006, 0.004]
    )
    dig_hour_probs = dig_hour_probs / dig_hour_probs.sum()
    tx_hour[m_dig] = rng.choice(np.arange(24), size=int(m_dig.sum()), p=dig_hour_probs)
    tx_min = rng.integers(0, 60, size=total_base_tx)
    tx_sec = rng.integers(0, 60, size=total_base_tx)

    # Vectorized timestamp construction via year-month base + offsets
    month_starts = np.array([np.datetime64(f"{obs_year}-{m:02d}-01T00:00:00", "s") for m in range(1, 13)])
    tx_ts_np = (
        month_starts[tx_month - 1]
        + (tx_day - 1).astype("timedelta64[D]")
        + tx_hour.astype("timedelta64[h]")
        + tx_min.astype("timedelta64[m]")
        + tx_sec.astype("timedelta64[s]")
    )

    # Sample positive EUR amounts conditioned on salary, balance, spend_mult, and transaction_type
    salaries = customers["estimated_salary"].to_numpy()[tx_cidx]
    balances = customers["balance"].to_numpy()[tx_cidx]
    spend_m = latents["spend_mult"][tx_cidx]
    fin_scale = np.clip((0.65 + 0.35 * (salaries / 100000.0) + 0.15 * (balances / 100000.0)) * spend_m, 0.40, 3.0)

    tx_amounts = np.empty(total_base_tx, dtype=np.float64)
    type_params = {
        "purchase": (3.72, 0.78),
        "bill_payment": (4.52, 0.55),
        "transfer": (5.35, 0.84),
        "deposit": (5.98, 0.80),
        "atm_withdrawal": (4.35, 0.52),
    }
    for tname, (mu, sigma) in type_params.items():
        mask = tx_types == tname
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        raw_vals = rng.lognormal(mean=mu, sigma=sigma, size=cnt) * fin_scale[mask]
        if tname == "atm_withdrawal":
            # Snap ATM withdrawals to realistic EUR 10 increments
            raw_vals = np.clip(np.round(raw_vals / 10.0) * 10.0, 10.0, 2000.0)
        else:
            raw_vals = np.clip(np.round(raw_vals, 2), min_amt, max_amt)
        tx_amounts[mask] = raw_vals

    base_tx_ids = np.array([f"TXN-{i:08d}" for i in range(1, total_base_tx + 1)], dtype=object)

    # Generate linked refunds referencing eligible 2025 purchases (negative EUR)
    cutoff_for_refund = np.datetime64("2025-12-30T20:00:00", "s")
    elig_purchase_idx = np.where((tx_types == "purchase") & (tx_ts_np <= cutoff_for_refund) & (tx_amounts >= 2.0))[0]
    refund_prob = float(gen_cfg["refund_base_probability"])
    ref_pick = elig_purchase_idx[rng.random(len(elig_purchase_idx)) < refund_prob]

    ref_ids: list[str] = []
    ref_cids: list[int] = []
    ref_ts_list: list[np.datetime64] = []
    ref_amts: list[float] = []
    ref_types: list[str] = []
    ref_chans: list[str] = []
    ref_rel_ids: list[str] = []

    as_of_s = np.datetime64("2025-12-31T23:59:59", "s")
    next_id_num = total_base_tx + 1

    for pidx in ref_pick:
        p_amt = float(tx_amounts[pidx])
        p_ts = tx_ts_np[pidx]
        p_cid = int(tx_cid[pidx])
        p_txid = str(base_tx_ids[pidx])
        p_chan = str(tx_channels[pidx])

        max_offset_sec = int((as_of_s - p_ts) / np.timedelta64(1, "s"))
        upper_sec = min(14 * 86400, max_offset_sec)
        if upper_sec <= 3600:
            continue

        mode_u = rng.random()
        if mode_u < 0.85:
            # Single full refund
            parts = [p_amt]
        elif mode_u < 0.97 or p_amt < 10.0:
            # Single partial refund
            frac = rng.uniform(0.25, 0.85)
            amt1 = round(max(min_amt, min(p_amt, p_amt * frac)), 2)
            parts = [amt1]
        else:
            # Two partial refunds whose cumulative sum never exceeds original purchase amount
            f1 = rng.uniform(0.20, 0.45)
            f2 = rng.uniform(0.20, 0.45)
            amt1 = round(p_amt * f1, 2)
            amt2 = round(min(p_amt - amt1, p_amt * f2), 2)
            if amt1 >= min_amt and amt2 >= min_amt and round(amt1 + amt2, 2) <= p_amt:
                parts = [amt1, amt2]
            else:
                parts = [round(p_amt * 0.5, 2)]

        prev_offset = 3600
        for part_amt in parts:
            if upper_sec <= prev_offset:
                break
            off_sec = int(rng.integers(prev_offset, upper_sec + 1))
            r_ts = p_ts + np.timedelta64(off_sec, "s")
            prev_offset = min(upper_sec, off_sec + 60)

            r_chan = p_chan if rng.random() < 0.85 else "Branch"
            ref_ids.append(f"TXN-{next_id_num:08d}")
            next_id_num += 1
            ref_cids.append(p_cid)
            ref_ts_list.append(r_ts)
            ref_amts.append(-float(part_amt))
            ref_types.append("refund")
            ref_chans.append(r_chan)
            ref_rel_ids.append(p_txid)

    base_df = pd.DataFrame(
        {
            "transaction_id": pd.Series(base_tx_ids, dtype="string"),
            "customer_id": tx_cid.astype(np.int64),
            "transaction_timestamp": pd.to_datetime(tx_ts_np),
            "transaction_amount": tx_amounts.astype(np.float64),
            "transaction_type": pd.Series(tx_types, dtype="string"),
            "transaction_channel": pd.Series(tx_channels, dtype="string"),
            "related_transaction_id": pd.Series([pd.NA] * total_base_tx, dtype="string"),
        }
    )

    ref_df = pd.DataFrame(
        {
            "transaction_id": pd.Series(ref_ids, dtype="string"),
            "customer_id": np.array(ref_cids, dtype=np.int64),
            "transaction_timestamp": pd.to_datetime(np.array(ref_ts_list, dtype="datetime64[s]")),
            "transaction_amount": np.array(ref_amts, dtype=np.float64),
            "transaction_type": pd.Series(ref_types, dtype="string"),
            "transaction_channel": pd.Series(ref_chans, dtype="string"),
            "related_transaction_id": pd.Series(ref_rel_ids, dtype="string"),
        }
    )

    full_tx = pd.concat([base_df, ref_df], ignore_index=True)
    full_tx = full_tx.sort_values(["transaction_timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)
    assert full_tx["transaction_timestamp"].max() <= as_of_ts
    return full_tx


def generate_monthly_app_usage(
    customers: pd.DataFrame,
    metadata: pd.DataFrame,
    panel: pd.DataFrame,
    transactions: pd.DataFrame,
    latents: dict[str, np.ndarray],
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate customer x eligible-month mobile app usage panel (including 0-login & Web Only)."""
    cidx = panel["cidx"].to_numpy()
    m_idx = panel["month_num"].to_numpy() - 1
    n_rows = len(panel)

    device_os = metadata["device_os"].to_numpy()[cidx]
    active = customers["active_member"].to_numpy()[cidx]
    act_mult = latents["activity_mult"][cidx]
    drift_mult = latents["drift_multipliers"][cidx, m_idx]
    churn_drift = latents["churn_drift_flag"][cidx]
    false_alarm = latents["false_alarm_flag"][cidx]
    exposure = panel["exposure"].to_numpy()
    dormant = panel["is_dormant"].to_numpy()

    # Count Mobile App transactions per (customer_id, month) for coherence
    mob_tx = transactions.loc[transactions["transaction_channel"] == "Mobile App", ["customer_id", "transaction_timestamp"]].copy()
    mob_tx["month"] = mob_tx["transaction_timestamp"].dt.strftime("%Y-%m")
    mob_counts = mob_tx.groupby(["customer_id", "month"], as_index=False).size().rename(columns={"size": "mob_tx_cnt"})

    panel_keys = panel[["customer_id", "month"]].copy()
    panel_keys = panel_keys.merge(mob_counts, on=["customer_id", "month"], how="left")
    mob_tx_cnt = panel_keys["mob_tx_cnt"].fillna(0).to_numpy(dtype=np.int64)

    is_web_only = device_os == "Web Only"
    is_mobile_user = ~is_web_only

    # Extra non-transactional mobile app logins (balance checks, notifications)
    base_extra = np.where(active == 1, 9.0, 3.5)
    mu_extra = base_extra * act_mult * drift_mult * exposure
    extra_logins = np.zeros(n_rows, dtype=np.int64)

    # Non-dormant mobile rows
    nd_mob = is_mobile_user & (~dormant) & (mu_extra > 0)
    n_disp = 3.5
    g_rates = rng.gamma(shape=n_disp, scale=mu_extra[nd_mob] / n_disp)
    extra_logins[nd_mob] = rng.poisson(g_rates)

    # Dormant mobile rows: 72% zero logins, 28% 1-2 quick balance checks
    d_mob = is_mobile_user & dormant
    d_cnt = int(d_mob.sum())
    d_vals = np.where(rng.random(d_cnt) < 0.72, 0, rng.integers(1, 3, size=d_cnt))
    extra_logins[d_mob] = d_vals

    app_logins = np.where(is_web_only, 0, np.clip(mob_tx_cnt + extra_logins, 0, 200)).astype(np.int64)

    # Failed mobile logins (0 strictly for Web Only; zero-inflated Poisson for mobile users)
    failed_logins = np.zeros(n_rows, dtype=np.int64)
    mob_idx = np.where(is_mobile_user)[0]
    p_has_fail = np.full(len(mob_idx), 0.16, dtype=np.float64)
    late = m_idx[mob_idx] >= 8
    p_has_fail += np.where(late & churn_drift[mob_idx], 0.08, 0.0)
    p_has_fail += np.where(late & false_alarm[mob_idx], 0.05, 0.0)
    has_fail = rng.random(len(mob_idx)) < p_has_fail
    fail_vals = np.zeros(len(mob_idx), dtype=np.int64)
    fail_vals[has_fail] = 1 + rng.poisson(0.75, size=int(has_fail.sum()))
    failed_logins[mob_idx] = np.clip(fail_vals, 0, 30)

    # Average session duration (seconds): structural NULL strictly when app_login_count == 0
    avg_session = np.full(n_rows, np.nan, dtype=np.float64)
    pos_login = app_logins > 0
    pos_cnt = int(pos_login.sum())
    dur = rng.gamma(shape=3.2, scale=60.0, size=pos_cnt)
    avg_session[pos_login] = np.round(np.clip(dur, 15.0, 3600.0), 1)

    return pd.DataFrame(
        {
            "customer_id": panel["customer_id"].astype(np.int64).to_numpy(),
            "month": panel["month"].astype("string"),
            "app_login_count": app_logins,
            "failed_login_count": failed_logins,
            "avg_session_duration_sec": avg_session,
        }
    )


def generate_support_tickets(
    customers: pd.DataFrame,
    metadata: pd.DataFrame,
    panel: pd.DataFrame,
    app_usage: pd.DataFrame,
    latents: dict[str, np.ndarray],
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate ticket-level customer support complaints with structural NULL resolution_hours when Open."""
    obs_year = int(cfg["temporal"]["observation_start"][:4])
    cidx = panel["cidx"].to_numpy()
    m_idx = panel["month_num"].to_numpy() - 1

    products = customers["products_number"].to_numpy()[cidx]
    ccard = customers["credit_card"].to_numpy()[cidx]
    device_os = metadata["device_os"].to_numpy()[cidx]
    failed = app_usage["failed_login_count"].to_numpy()
    exposure = panel["exposure"].to_numpy()
    churn_drift = latents["churn_drift_flag"][cidx]
    false_alarm = latents["false_alarm_flag"][cidx]

    lam = 0.048 * exposure
    lam *= np.where(failed > 0, 1.45, 1.0)
    lam *= np.where(products >= 3, 1.35, 1.0)
    late = m_idx >= 8
    lam *= np.where(late & churn_drift, 1.65, 1.0)
    lam *= np.where(late & false_alarm, 1.30, 1.0)

    ticket_counts = np.clip(rng.poisson(lam), 0, 4)
    exp_idx = np.repeat(np.arange(len(panel), dtype=np.int32), ticket_counts)
    n_tkt = len(exp_idx)

    tkt_cid = panel["customer_id"].to_numpy()[exp_idx]
    tkt_month = panel["month_num"].to_numpy()[exp_idx]
    tkt_sday = panel["start_day"].to_numpy()[exp_idx]
    tkt_eday = panel["end_day"].to_numpy()[exp_idx]
    tkt_os = device_os[exp_idx]
    tkt_cc = ccard[exp_idx]
    tkt_failed = failed[exp_idx]

    day_span = (tkt_eday - tkt_sday + 1).astype(np.int32)
    tkt_day = tkt_sday + np.floor(rng.random(n_tkt) * day_span).astype(np.int32)
    tkt_dates = [date(obs_year, int(m), int(d)) for m, d in zip(tkt_month, tkt_day)]

    cats = np.array(cfg["enums"]["issue_categories"], dtype=object)
    # Order: [App Technical Issue, Card & Payment, Fee Dispute, Transfer Delay, Account Access, General Inquiry]
    issue_cats = np.empty(n_tkt, dtype=object)
    statuses = np.empty(n_tkt, dtype=object)
    res_hours = np.full(n_tkt, np.nan, dtype=np.float64)

    for i in range(n_tkt):
        w = np.array([0.20, 0.22, 0.17, 0.16, 0.13, 0.12], dtype=np.float64)
        if tkt_os[i] == "Web Only":
            w[0] = 0.02  # Web Only rarely files mobile App Technical Issues
            w[4] += 0.10
            w[3] += 0.08
        if tkt_cc[i] == 0:
            w[1] *= 0.45
        if tkt_failed[i] > 0:
            w[0] += 0.10
            w[4] += 0.12
        w = w / w.sum()
        issue_cats[i] = rng.choice(cats, p=w)

        td = tkt_dates[i]
        if td >= date(obs_year, 12, 18):
            st = rng.choice(["Resolved", "Escalated", "Open"], p=[0.38, 0.14, 0.48])
        elif td >= date(obs_year, 12, 1):
            st = rng.choice(["Resolved", "Escalated", "Open"], p=[0.74, 0.14, 0.12])
        else:
            st = rng.choice(["Resolved", "Escalated", "Open"], p=[0.88, 0.105, 0.015])
        statuses[i] = st

        if st == "Resolved":
            res_hours[i] = round(float(np.clip(rng.lognormal(mean=2.9, sigma=0.85), 0.5, 480.0)), 1)
        elif st == "Escalated":
            res_hours[i] = round(float(np.clip(rng.lognormal(mean=4.4, sigma=0.70), 4.0, 720.0)), 1)
        # Open -> strictly NaN (structural null)

    df = pd.DataFrame(
        {
            "ticket_id": pd.Series([f"TKT-{i:06d}" for i in range(1, n_tkt + 1)], dtype="string"),
            "customer_id": tkt_cid.astype(np.int64),
            "ticket_date": pd.to_datetime(tkt_dates),
            "issue_category": pd.Series(issue_cats, dtype="string"),
            "resolution_status": pd.Series(statuses, dtype="string"),
            "resolution_hours": res_hours,
        }
    )
    df = df.sort_values(["ticket_date", "ticket_id"], kind="mergesort").reset_index(drop=True)
    # Reassign sequential IDs in chronological order
    df["ticket_id"] = pd.Series([f"TKT-{i:06d}" for i in range(1, len(df) + 1)], dtype="string")
    return df


def run_generate_pristine(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute Stage A pristine synthetic generation and save outputs + generation log."""
    t0 = time.perf_counter()
    cfg = cfg or load_config()
    ensure_phase1_dirs(cfg)

    seed = int(cfg["random_seed"])
    rng = np.random.default_rng(seed)
    Faker.seed(seed)
    fake = Faker(["fr_FR", "de_DE", "es_ES"])

    rp = cfg["resolved_paths"]
    kaggle_path = rp["kaggle_raw_csv"]
    kaggle_sha = sha256_file(kaggle_path)
    customers = pd.read_csv(kaggle_path)

    metadata = generate_customer_metadata(customers, cfg, rng, fake)
    latents = _build_customer_latents(customers, metadata, cfg, rng)
    panel = _build_eligible_month_grid(customers, metadata, latents, cfg, rng)
    transactions = generate_transactions(customers, metadata, panel, latents, cfg, rng)
    app_usage = generate_monthly_app_usage(customers, metadata, panel, transactions, latents, cfg, rng)
    tickets = generate_support_tickets(customers, metadata, panel, app_usage, latents, cfg, rng)

    pdir = rp["synthetic_pristine_dir"]
    pf = cfg["files"]["pristine"]

    meta_out = metadata.copy()
    meta_out["account_open_date"] = meta_out["account_open_date"].dt.strftime("%Y-%m-%d")
    meta_out.to_csv(pdir / pf["customer_metadata"], index=False)

    transactions.to_parquet(pdir / pf["transactions"], index=False)
    app_usage.to_parquet(pdir / pf["monthly_app_usage"], index=False)

    tkt_out = tickets.copy()
    tkt_out["ticket_date"] = tkt_out["ticket_date"].dt.strftime("%Y-%m-%d")
    tkt_out.to_csv(pdir / pf["support_tickets"], index=False)

    elapsed = round(time.perf_counter() - t0, 2)
    gen_log = {
        "schema_version": cfg["schema_version"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "random_seed": seed,
        "elapsed_seconds": elapsed,
        "kaggle_base": {
            "path": cfg["paths"]["kaggle_raw_csv"],
            "sha256": kaggle_sha,
            "rows": int(len(customers)),
            "columns": int(customers.shape[1]),
        },
        "pristine_tables": {
            "customer_metadata": {
                "rows": int(len(metadata)),
                "device_os_counts": metadata["device_os"].value_counts().to_dict(),
                "account_open_date_min": str(metadata["account_open_date"].min().date()),
                "account_open_date_max": str(metadata["account_open_date"].max().date()),
            },
            "transactions": {
                "rows": int(len(transactions)),
                "type_counts": transactions["transaction_type"].value_counts().to_dict(),
                "channel_counts": transactions["transaction_channel"].value_counts().to_dict(),
                "refund_rows": int((transactions["transaction_type"] == "refund").sum()),
                "timestamp_min": str(transactions["transaction_timestamp"].min()),
                "timestamp_max": str(transactions["transaction_timestamp"].max()),
            },
            "monthly_app_usage": {
                "rows": int(len(app_usage)),
                "zero_login_rows": int((app_usage["app_login_count"] == 0).sum()),
                "structural_null_session_rows": int(app_usage["avg_session_duration_sec"].isna().sum()),
            },
            "support_tickets": {
                "rows": int(len(tickets)),
                "status_counts": tickets["resolution_status"].value_counts().to_dict(),
                "category_counts": tickets["issue_category"].value_counts().to_dict(),
                "structural_null_hours_rows": int(tickets["resolution_hours"].isna().sum()),
            },
        },
        "drift_cohort_summary": {
            "churn_with_drift_count": int(latents["churn_drift_flag"].sum()),
            "non_churn_false_alarm_count": int(latents["false_alarm_flag"].sum()),
        },
    }

    log_path = rp["synthetic_logs_dir"] / cfg["files"]["logs"]["generation"]
    with log_path.open("w", encoding="utf-8") as f:
        json.dump(gen_log, f, indent=2)

    return gen_log


if __name__ == "__main__":
    summary = run_generate_pristine()
    print(json.dumps(summary, indent=2))
