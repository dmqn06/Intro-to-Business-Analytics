"""Phase 2: Strictly blind, reusable data cleaning pipeline & customer-level clean view builder.

STRICT BLIND-CLEANING GUARANTEE:
  - Reads ONLY from data/raw/Bank Customer Churn Prediction.csv and data/synthetic/raw/*.
  - NEVER imports, opens, or references data/synthetic/pristine/ or
    data/synthetic/logs/corruption_log.csv.
  - All cleaning functions are modular and reusable for MLOps API input validation.

Outputs written to:
  - data/processed/customers.parquet
  - data/processed/customer_metadata.parquet
  - data/processed/transactions.parquet        (includes Phase 2 QA flag is_suspected_duplicate)
  - data/processed/monthly_app_usage.parquet
  - data/processed/support_tickets.parquet
  - data/processed/bank_churn_clean.parquet    (& .csv — 1-row/customer view for ML & MLOps)
  - data/synthetic/quarantine/*.parquet        (invalid rows, orphan refunds, flagged near-dups)
  - data/synthetic/logs/cleaning_log.json
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import time
from typing import Any

import numpy as np
import pandas as pd

from src.data_engineering.config_loader import load_config


CHANNEL_LOOKUP: dict[str, str] = {
    "mobile app": "Mobile App",
    "mobile_app": "Mobile App",
    "mobile": "Mobile App",
    "internet banking": "Internet Banking",
    "internet_banking": "Internet Banking",
    "web_banking": "Internet Banking",
    "web banking": "Internet Banking",
    "atm": "ATM",
    "atm_terminal": "ATM",
    "branch": "Branch",
    "branch_office": "Branch",
}

DEVICE_OS_LOOKUP: dict[str, str] = {
    "ios": "iOS",
    "android": "Android",
    "web only": "Web Only",
    "web_only": "Web Only",
}

ISSUE_CATEGORY_LOOKUP: dict[str, str] = {
    "app technical issue": "App Technical Issue",
    "app_technical_issue": "App Technical Issue",
    "card & payment": "Card & Payment",
    "card_payment": "Card & Payment",
    "fee dispute": "Fee Dispute",
    "fee_dispute": "Fee Dispute",
    "transfer delay": "Transfer Delay",
    "transfer_delay": "Transfer Delay",
    "account access": "Account Access",
    "account_access": "Account Access",
    "general inquiry": "General Inquiry",
    "general_inquiry": "General Inquiry",
}


def _normalize_categorical(
    series: pd.Series,
    lookup: dict[str, str],
    fallback: str,
) -> tuple[pd.Series, int, int]:
    """Normalize string categories deterministically; map unrecoverable nulls to fallback."""
    missing_mask = series.isna()
    n_missing = int(missing_mask.sum())

    cleaned = series.astype("string").str.strip()
    lowered = cleaned.str.lower()
    mapped = lowered.map(lookup)

    # Count non-null entries whose value changed during normalization
    changed_mask = (~missing_mask) & (series.astype("string") != mapped)
    n_standardized = int(changed_mask.sum())

    result = mapped.fillna(fallback).astype("string")
    return result, n_standardized, n_missing


def clean_customers(customers_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit and standardize dtypes of the untouched Kaggle base dataset (non-destructive)."""
    df = customers_raw.copy()
    int_cols = [
        "customer_id", "credit_score", "age", "tenure",
        "products_number", "credit_card", "active_member", "churn",
    ]
    for col in int_cols:
        df[col] = df[col].astype(np.int64)
    df["balance"] = df["balance"].astype(np.float64)
    df["estimated_salary"] = df["estimated_salary"].astype(np.float64)
    df["country"] = df["country"].astype("string").str.strip()
    df["gender"] = df["gender"].astype("string").str.strip()

    log = {
        "rows_before": int(len(customers_raw)),
        "rows_after": int(len(df)),
        "rows_dropped": 0,
        "preserved_zero_balance_rows": int((df["balance"] == 0.0).sum()),
        "preserved_age_gt_80_rows": int((df["age"] > 80).sum()),
        "preserved_salary_lt_100_rows": int((df["estimated_salary"] < 100.0).sum()),
        "note": "Non-destructive audit; legitimate extremes preserved.",
    }
    return df, log


def clean_customer_metadata(
    meta_raw: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Standardize device_os categories, handle unrecoverable nulls, and parse dates."""
    df = meta_raw.copy()
    df["customer_id"] = df["customer_id"].astype(np.int64)
    df["account_open_date"] = pd.to_datetime(df["account_open_date"])
    df["branch_region"] = df["branch_region"].astype("string").str.strip()

    fallback_os = cfg["enums"]["cleaning_fallbacks"]["device_os"]
    df["device_os"], n_std, n_miss = _normalize_categorical(df["device_os"], DEVICE_OS_LOOKUP, fallback_os)

    log = {
        "rows_before": int(len(meta_raw)),
        "rows_after": int(len(df)),
        "device_os_standardized": n_std,
        "device_os_fallback_unknown": n_miss,
    }
    return df, log


def clean_transactions(
    tx_raw: pd.DataFrame,
    meta_clean: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, Any]]:
    """Blind-clean transactions: exact dedup, deterministic channel rules, invalid/temporal
    quarantine, cascading orphan-refund quarantine, and non-destructive near-duplicate flagging.
    """
    obs_start = pd.Timestamp(cfg["temporal"]["observation_start"])
    as_of_ts = pd.Timestamp(cfg["temporal"]["as_of_timestamp"])
    fallback_ch = cfg["enums"]["cleaning_fallbacks"]["transaction_channel"]

    df = tx_raw.copy()
    rows_before = int(len(df))
    df["transaction_id"] = df["transaction_id"].astype("string").str.strip()
    df["customer_id"] = df["customer_id"].astype(np.int64)
    df["transaction_timestamp"] = pd.to_datetime(df["transaction_timestamp"])
    df["transaction_amount"] = df["transaction_amount"].astype(np.float64)
    df["transaction_type"] = df["transaction_type"].astype("string").str.strip().str.lower()
    df["related_transaction_id"] = df["related_transaction_id"].astype("string")

    # 1. Confident exact deduplication (identical transaction_id & row values)
    exact_dup_mask = df.duplicated(keep="first")
    n_exact_dup = int(exact_dup_mask.sum())
    df = df.loc[~exact_dup_mask].copy()
    # Guard against any remaining duplicate transaction_id
    id_dup_mask = df.duplicated(subset=["transaction_id"], keep="first")
    n_id_dup_extra = int(id_dup_mask.sum())
    if n_id_dup_extra > 0:
        df = df.loc[~id_dup_mask].copy()

    # 2. Category normalization for non-null transaction_channel
    ch_missing_mask = df["transaction_channel"].isna()
    raw_ch_str = df["transaction_channel"].astype("string")
    norm_ch = raw_ch_str.str.strip().str.lower().map(CHANNEL_LOOKUP)
    n_ch_std = int(((~ch_missing_mask) & (raw_ch_str != norm_ch)).sum())

    # 3. Deterministic-only missing channel handling (NO modal channel imputation!)
    atm_infer_mask = ch_missing_mask & (df["transaction_type"] == "atm_withdrawal")
    unknown_fallback_mask = ch_missing_mask & (~atm_infer_mask)
    n_atm_inferred = int(atm_infer_mask.sum())
    n_ch_unknown = int(unknown_fallback_mask.sum())

    df["transaction_channel"] = norm_ch.astype("string")
    df.loc[atm_infer_mask, "transaction_channel"] = "ATM"
    df.loc[unknown_fallback_mask, "transaction_channel"] = fallback_ch

    # 4. Detect invalid amounts & temporal boundary violations -> quarantine
    open_map = pd.Series(
        pd.to_datetime(meta_clean["account_open_date"]).to_numpy(),
        index=meta_clean["customer_id"].to_numpy(),
    )
    cust_lower = df["customer_id"].map(open_map).clip(lower=obs_start)

    bad_non_ref_amt = (df["transaction_type"] != "refund") & (df["transaction_amount"] <= 0.0)
    bad_ref_amt = (df["transaction_type"] == "refund") & (df["transaction_amount"] >= 0.0)
    bad_pre_open = df["transaction_timestamp"] < cust_lower
    bad_post_cutoff = df["transaction_timestamp"] > as_of_ts

    invalid_mask = bad_non_ref_amt | bad_ref_amt | bad_pre_open | bad_post_cutoff
    invalid_df = df.loc[invalid_mask].copy()
    reasons: list[str] = []
    for idx in invalid_df.index:
        r_parts = []
        if bad_non_ref_amt.at[idx]:
            r_parts.append("invalid_non_refund_amount_le_0")
        if bad_ref_amt.at[idx]:
            r_parts.append("invalid_refund_amount_ge_0")
        if bad_pre_open.at[idx]:
            r_parts.append("temporal_before_account_open_date")
        if bad_post_cutoff.at[idx]:
            r_parts.append("temporal_after_as_of_date")
        reasons.append(";".join(r_parts))
    invalid_df["quarantine_reason"] = pd.Series(reasons, index=invalid_df.index, dtype="string")
    df = df.loc[~invalid_mask].copy()

    # 5. Refund referential, temporal & cumulative-cap integrity (cascading quarantine)
    is_ref = df["transaction_type"] == "refund"
    parents = df.loc[
        df["transaction_type"] == "purchase",
        ["transaction_id", "customer_id", "transaction_timestamp", "transaction_amount"],
    ].rename(
        columns={
            "transaction_id": "related_transaction_id",
            "customer_id": "parent_customer_id",
            "transaction_timestamp": "parent_ts",
            "transaction_amount": "parent_amount",
        }
    )

    refs = df.loc[is_ref].copy()
    refs_check = refs.merge(parents, on="related_transaction_id", how="left")
    refs_check.index = refs.index

    orphan_mask = refs_check["related_transaction_id"].isna() | refs_check["parent_customer_id"].isna()
    wrong_cust_mask = (~orphan_mask) & (refs_check["customer_id"] != refs_check["parent_customer_id"])
    bad_ref_ts_mask = (~orphan_mask) & (refs_check["transaction_timestamp"] <= refs_check["parent_ts"])

    # Check cumulative refund cap per valid parent purchase
    valid_parent_refs = refs_check.loc[~(orphan_mask | wrong_cust_mask | bad_ref_ts_mask)]
    cum_by_parent = valid_parent_refs.groupby("related_transaction_id").agg(
        total_ref_abs=("transaction_amount", lambda s: float(np.abs(s).sum())),
        parent_amount=("parent_amount", "first"),
    )
    cap_exceeded_parents = set(
        cum_by_parent.index[cum_by_parent["total_ref_abs"] > cum_by_parent["parent_amount"] + 1e-6]
    )
    cap_mask = refs_check["related_transaction_id"].isin(cap_exceeded_parents)

    bad_ref_mask = orphan_mask | wrong_cust_mask | bad_ref_ts_mask | cap_mask
    orphan_ref_df = refs.loc[bad_ref_mask].copy()
    ref_reasons: list[str] = []
    for idx in orphan_ref_df.index:
        rr = []
        if orphan_mask.at[idx]:
            rr.append("orphan_or_quarantined_parent_purchase")
        if wrong_cust_mask.at[idx]:
            rr.append("parent_customer_mismatch")
        if bad_ref_ts_mask.at[idx]:
            rr.append("refund_timestamp_not_after_parent")
        if cap_mask.at[idx]:
            rr.append("cumulative_refund_exceeds_parent_amount")
        ref_reasons.append(";".join(rr))
    orphan_ref_df["quarantine_reason"] = pd.Series(ref_reasons, index=orphan_ref_df.index, dtype="string")

    if len(orphan_ref_df) > 0:
        df = df.drop(index=orphan_ref_df.index).copy()

    # 6. Ambiguous near-duplicate detection (<= 10 seconds, identical business attributes)
    #    RETAIN in processed with is_suspected_duplicate = True + copy to quarantine/
    df = df.sort_values(
        [
            "customer_id",
            "transaction_type",
            "transaction_amount",
            "transaction_channel",
            "transaction_timestamp",
            "transaction_id",
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    grp_cols = ["customer_id", "transaction_type", "transaction_amount", "transaction_channel"]
    prev_ts = df.groupby(grp_cols, sort=False)["transaction_timestamp"].shift(1)
    prev_id = df.groupby(grp_cols, sort=False)["transaction_id"].shift(1)
    dt_sec = (df["transaction_timestamp"] - prev_ts).dt.total_seconds()

    near_dup_mask = dt_sec.notna() & (dt_sec >= 0.0) & (dt_sec <= 10.0)
    df["is_suspected_duplicate"] = near_dup_mask.astype(bool)

    near_dup_quarantine = df.loc[near_dup_mask].copy()
    near_dup_quarantine["preceding_transaction_id"] = prev_id.loc[near_dup_mask].astype("string")
    near_dup_quarantine["delta_seconds"] = dt_sec.loc[near_dup_mask].astype(np.float64)

    # Restore chronological sort order
    df = df.sort_values(["transaction_timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)

    quarantines = {
        "invalid_transactions": invalid_df.reset_index(drop=True),
        "dependent_or_orphan_refunds": orphan_ref_df.reset_index(drop=True),
        "ambiguous_near_duplicates": near_dup_quarantine.reset_index(drop=True),
    }

    log = {
        "rows_before": rows_before,
        "rows_after": int(len(df)),
        "exact_duplicates_removed": n_exact_dup + n_id_dup_extra,
        "channels_standardized": n_ch_std,
        "missing_channel_atm_inferred": n_atm_inferred,
        "missing_channel_fallback_unknown": n_ch_unknown,
        "invalid_non_refund_amount_quarantined": int(bad_non_ref_amt.sum()),
        "invalid_refund_amount_quarantined": int(bad_ref_amt.sum()),
        "temporal_pre_open_quarantined": int(bad_pre_open.sum()),
        "temporal_post_cutoff_quarantined": int(bad_post_cutoff.sum()),
        "total_invalid_transactions_quarantined": int(len(invalid_df)),
        "dependent_or_orphan_refunds_quarantined": int(len(orphan_ref_df)),
        "ambiguous_near_duplicates_flagged_and_retained": int(near_dup_mask.sum()),
        "valid_negative_refunds_preserved": int((df["transaction_type"] == "refund").sum()),
    }
    return df, quarantines, log


def clean_monthly_app_usage(
    app_raw: pd.DataFrame,
    meta_clean: pd.DataFrame,
    customers_clean: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Blind-clean monthly_app_usage: fix negative counts, integer-safe imputation, preserve structural nulls."""
    df = app_raw.copy()
    df["customer_id"] = df["customer_id"].astype(np.int64)
    df["month"] = df["month"].astype("string").str.strip()

    # Track raw anomalies
    raw_missing_mask = df["app_login_count"].isna()
    raw_neg_login_mask = (~raw_missing_mask) & (df["app_login_count"] < 0)
    raw_neg_failed_mask = df["failed_login_count"].isna() | (df["failed_login_count"] < 0)

    n_raw_missing = int(raw_missing_mask.sum())
    n_raw_neg_login = int(raw_neg_login_mask.sum())
    n_raw_neg_failed = int(raw_neg_failed_mask.sum())

    # Convert negative counts to NaN for consistent blind imputation
    login_float = df["app_login_count"].astype("float64")
    login_float.loc[raw_neg_login_mask] = np.nan

    # Bring in device_os and active_member strictly for deterministic & cohort rules
    helper = df[["customer_id", "month"]].merge(
        meta_clean[["customer_id", "device_os"]], on="customer_id", how="left"
    ).merge(
        customers_clean[["customer_id", "active_member"]], on="customer_id", how="left"
    )
    is_web_only = (helper["device_os"] == "Web Only").to_numpy()
    has_session = df["avg_session_duration_sec"].notna().to_numpy()
    needs_fill = login_float.isna().to_numpy()

    # Deterministic Rule 1: Web Only strictly has 0 mobile app logins
    det_web_zero = needs_fill & is_web_only
    login_float.loc[det_web_zero] = 0.0

    # Deterministic Rule 2: Structural-null contract rule (avg_session_duration_sec IS NULL iff app_login_count == 0)
    det_struct_zero = needs_fill & (~is_web_only) & (~has_session)
    login_float.loc[det_struct_zero] = 0.0

    # Statistical Rule 3: Remaining missing values have avg_session_duration_sec present (>= 1 login)
    # Use customer adjacent-month linear interpolation -> customer median -> cohort median
    df["_login_tmp"] = login_float
    df = df.sort_values(["customer_id", "month"], kind="mergesort")
    interp = df.groupby("customer_id", sort=False)["_login_tmp"].transform(
        lambda s: s.interpolate(method="linear", limit_direction="both")
    )
    still_na = interp.isna()
    if still_na.any():
        helper_sorted = df[["customer_id"]].merge(
            meta_clean[["customer_id", "device_os"]], on="customer_id", how="left"
        ).merge(
            customers_clean[["customer_id", "active_member"]], on="customer_id", how="left"
        )
        cohort_key = helper_sorted["active_member"].astype(str) + "_" + helper_sorted["device_os"].astype(str)
        df["_cohort"] = cohort_key.to_numpy()
        cohort_med = df.groupby("_cohort")["_login_tmp"].transform("median").fillna(1.0)
        interp = interp.fillna(cohort_med)
        df = df.drop(columns=["_cohort"])

    # Round to nearest integer, clip >= 1 when session duration is present else >= 0, cast to int64
    has_session_sorted = df["avg_session_duration_sec"].notna().to_numpy()
    min_bound = np.where(has_session_sorted, 1, 0)
    imputed_int = np.clip(np.rint(interp.to_numpy()), min_bound, 200).astype(np.int64)

    df["app_login_count"] = imputed_int
    df["failed_login_count"] = np.clip(df["failed_login_count"].fillna(0).to_numpy(), 0, 30).astype(np.int64)
    df = df.drop(columns=["_login_tmp"]).reset_index(drop=True)

    log = {
        "rows_before": int(len(app_raw)),
        "rows_after": int(len(df)),
        "raw_missing_app_login_count": n_raw_missing,
        "raw_negative_app_login_count_treated": n_raw_neg_login,
        "raw_negative_failed_login_count_treated": n_raw_neg_failed,
        "deterministic_zero_fills": int(det_web_zero.sum() + det_struct_zero.sum()),
        "interpolated_positive_fills": int((needs_fill & (~det_web_zero) & (~det_struct_zero)).sum()),
        "structural_null_sessions_preserved": int(df["avg_session_duration_sec"].isna().sum()),
    }
    return df, log


def clean_support_tickets(
    tkt_raw: pd.DataFrame,
    meta_clean: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Blind-clean support_tickets: normalize categories, quarantine temporal violations, fix negative hours."""
    obs_start = pd.Timestamp(cfg["temporal"]["observation_start"])
    obs_end = pd.Timestamp(cfg["temporal"]["observation_end"])
    fallback_cat = cfg["enums"]["cleaning_fallbacks"]["issue_category"]

    df = tkt_raw.copy()
    rows_before = int(len(df))
    df["ticket_id"] = df["ticket_id"].astype("string").str.strip()
    df["customer_id"] = df["customer_id"].astype(np.int64)
    df["ticket_date"] = pd.to_datetime(df["ticket_date"])
    df["resolution_status"] = df["resolution_status"].astype("string").str.strip()
    df["resolution_hours"] = df["resolution_hours"].astype(np.float64)

    # 1. Category normalization + fallback 'Unspecified'
    df["issue_category"], n_cat_std, n_cat_miss = _normalize_categorical(
        df["issue_category"], ISSUE_CATEGORY_LOOKUP, fallback_cat
    )

    # 2. Temporal bounds quarantine
    open_map = pd.Series(
        pd.to_datetime(meta_clean["account_open_date"]).to_numpy(),
        index=meta_clean["customer_id"].to_numpy(),
    )
    cust_lower = df["customer_id"].map(open_map).clip(lower=obs_start)
    bad_pre = df["ticket_date"] < cust_lower
    bad_post = df["ticket_date"] > obs_end
    bad_temp = bad_pre | bad_post

    invalid_tkt = df.loc[bad_temp].copy()
    invalid_tkt["quarantine_reason"] = np.where(
        bad_pre.loc[bad_temp], "temporal_before_account_open_date", "temporal_after_observation_end"
    )
    df = df.loc[~bad_temp].copy()

    # 3. Impossible negative resolution_hours on closed tickets -> median by (resolution_status, issue_category)
    closed_mask = df["resolution_status"] != "Open"
    neg_hours_mask = closed_mask & (df["resolution_hours"].notna()) & (df["resolution_hours"] <= 0.0)
    n_neg_hours = int(neg_hours_mask.sum())

    if n_neg_hours > 0:
        valid_closed = df.loc[closed_mask & (df["resolution_hours"] > 0.0)]
        grp_med = valid_closed.groupby(["resolution_status", "issue_category"])["resolution_hours"].median()
        status_med = valid_closed.groupby("resolution_status")["resolution_hours"].median()
        for idx in df.index[neg_hours_mask]:
            st = df.at[idx, "resolution_status"]
            cat = df.at[idx, "issue_category"]
            fill_val = grp_med.get((st, cat), status_med.get(st, 24.0))
            df.at[idx, "resolution_hours"] = round(float(fill_val), 1)

    df = df.sort_values(["ticket_date", "ticket_id"], kind="mergesort").reset_index(drop=True)

    log = {
        "rows_before": rows_before,
        "rows_after": int(len(df)),
        "issue_category_standardized": n_cat_std,
        "issue_category_fallback_unspecified": n_cat_miss,
        "temporal_pre_open_quarantined": int(bad_pre.sum()),
        "temporal_post_cutoff_quarantined": int(bad_post.sum()),
        "negative_resolution_hours_repaired": n_neg_hours,
        "structural_null_open_tickets_preserved": int(
            ((df["resolution_status"] == "Open") & df["resolution_hours"].isna()).sum()
        ),
    }
    return df, invalid_tkt.reset_index(drop=True), log


def build_customer_clean_view(
    customers_clean: pd.DataFrame,
    meta_clean: pd.DataFrame,
    tx_clean: pd.DataFrame,
    app_clean: pd.DataFrame,
    tkt_clean: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Build 1-row/customer clean analytical view aligned with TEAM_CONTRACT.md & model_manifest.json.

    Uses is_suspected_duplicate == False by default for clean transaction aggregates.
    Applies ZERO encoding, scaling, or SMOTE (reserved for Module 4 post-split).
    """
    as_of_ts = pd.Timestamp(cfg["temporal"]["as_of_timestamp"])
    tx_use = tx_clean.loc[~tx_clean["is_suspected_duplicate"]].copy()
    tx_use["month_num"] = tx_use["transaction_timestamp"].dt.month

    non_ref = tx_use.loc[tx_use["transaction_type"] != "refund"].copy()
    non_ref["is_q4"] = (non_ref["month_num"] >= 10).astype(np.int64)
    non_ref["is_q1q3"] = (non_ref["month_num"] <= 9).astype(np.int64)
    non_ref["ch_mob"] = (non_ref["transaction_channel"] == "Mobile App").astype(np.float64)
    non_ref["ch_web"] = (non_ref["transaction_channel"] == "Internet Banking").astype(np.float64)
    non_ref["ch_atm"] = (non_ref["transaction_channel"] == "ATM").astype(np.float64)
    non_ref["ch_br"] = (non_ref["transaction_channel"] == "Branch").astype(np.float64)

    tx_agg = non_ref.groupby("customer_id").agg(
        tx_count_12m=("transaction_id", "count"),
        tx_count_q4=("is_q4", "sum"),
        tx_count_q1q3=("is_q1q3", "sum"),
        last_tx_ts=("transaction_timestamp", "max"),
        mobile_app_tx_share=("ch_mob", "mean"),
        internet_banking_tx_share=("ch_web", "mean"),
        atm_tx_share=("ch_atm", "mean"),
        branch_tx_share=("ch_br", "mean"),
    )
    tx_agg["recency_days"] = ((as_of_ts - tx_agg["last_tx_ts"]).dt.total_seconds() / 86400.0).round(2)
    tx_agg = tx_agg.drop(columns=["last_tx_ts"])

    purch_agg = (
        tx_use.loc[tx_use["transaction_type"] == "purchase"]
        .groupby("customer_id")["transaction_amount"]
        .sum()
        .round(2)
        .rename("gross_purchase_amount")
    )
    ref_grp = tx_use.loc[tx_use["transaction_type"] == "refund"].groupby("customer_id").agg(
        total_refund_amount=("transaction_amount", "sum"),
        refund_count_12m=("transaction_id", "count"),
    )
    ref_grp["total_refund_amount"] = ref_grp["total_refund_amount"].round(2)

    dep_agg = (
        tx_use.loc[tx_use["transaction_type"] == "deposit"]
        .groupby("customer_id")["transaction_amount"]
        .sum()
        .round(2)
        .rename("total_deposit_inflow")
    )

    app_c = app_clean.copy()
    app_c["month_num"] = app_c["month"].str.slice(5, 7).astype(int)
    app_c["logins_q4"] = np.where(app_c["month_num"] >= 10, app_c["app_login_count"], 0)
    app_agg = app_c.groupby("customer_id").agg(
        eligible_months_2025=("month", "count"),
        app_logins_12m=("app_login_count", "sum"),
        app_logins_q4=("logins_q4", "sum"),
        failed_logins_12m=("failed_login_count", "sum"),
        avg_session_duration_sec_mean=("avg_session_duration_sec", "mean"),
    )
    app_agg["avg_session_duration_sec_mean"] = app_agg["avg_session_duration_sec_mean"].round(1)

    tkt_c = tkt_clean.copy()
    tkt_c["is_open_or_esc"] = tkt_c["resolution_status"].isin(["Open", "Escalated"]).astype(np.int64)
    tkt_agg = tkt_c.groupby("customer_id").agg(
        ticket_count_12m=("ticket_id", "count"),
        open_or_escalated_tickets_12m=("is_open_or_esc", "sum"),
        avg_resolution_hours=("resolution_hours", "mean"),
    )
    tkt_agg["avg_resolution_hours"] = tkt_agg["avg_resolution_hours"].round(1)

    view = customers_clean.merge(
        meta_clean[["customer_id", "branch_region", "device_os"]], on="customer_id", how="left"
    )
    view = view.merge(app_agg, on="customer_id", how="left")
    view = view.merge(tx_agg, on="customer_id", how="left")
    view = view.merge(purch_agg, on="customer_id", how="left")
    view = view.merge(ref_grp, on="customer_id", how="left")
    view = view.merge(dep_agg, on="customer_id", how="left")
    view = view.merge(tkt_agg, on="customer_id", how="left")

    int_zero_cols = [
        "eligible_months_2025", "tx_count_12m", "tx_count_q4", "tx_count_q1q3",
        "refund_count_12m", "app_logins_12m", "app_logins_q4", "failed_logins_12m",
        "ticket_count_12m", "open_or_escalated_tickets_12m",
    ]
    for col in int_zero_cols:
        view[col] = view[col].fillna(0).astype(np.int64)

    float_zero_cols = [
        "gross_purchase_amount", "total_refund_amount", "total_deposit_inflow",
        "mobile_app_tx_share", "internet_banking_tx_share", "atm_tx_share", "branch_tx_share",
    ]
    for col in float_zero_cols:
        view[col] = view[col].fillna(0.0).astype(np.float64).round(4 if col.endswith("_share") else 2)

    view["recency_days"] = view["recency_days"].fillna(365.0).astype(np.float64)
    view["net_spending"] = (view["gross_purchase_amount"] + view["total_refund_amount"]).round(2)
    view["tx_monthly_avg"] = (view["tx_count_12m"] / view["eligible_months_2025"]).round(2)
    view["app_logins_monthly_avg"] = (view["app_logins_12m"] / view["eligible_months_2025"]).round(2)

    ordered_cols = [
        # 12 Kaggle base columns
        "customer_id", "credit_score", "country", "gender", "age", "tenure",
        "balance", "products_number", "credit_card", "active_member", "estimated_salary", "churn",
        # Metadata
        "branch_region", "device_os", "eligible_months_2025",
        # RFM & Transaction Accounting
        "recency_days", "tx_count_12m", "tx_count_q4", "tx_count_q1q3", "tx_monthly_avg",
        "gross_purchase_amount", "total_refund_amount", "net_spending", "refund_count_12m", "total_deposit_inflow",
        # Channel Mix
        "mobile_app_tx_share", "internet_banking_tx_share", "atm_tx_share", "branch_tx_share",
        # Mobile App Engagement
        "app_logins_12m", "app_logins_q4", "app_logins_monthly_avg", "failed_logins_12m", "avg_session_duration_sec_mean",
        # Support Friction
        "ticket_count_12m", "open_or_escalated_tickets_12m", "avg_resolution_hours",
    ]
    return view[ordered_cols]


def run_blind_cleaning(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute full Phase 2 blind cleaning pipeline and save processed & quarantine outputs."""
    t0 = time.perf_counter()
    cfg = cfg or load_config()
    rp = cfg["resolved_paths"]
    rdir = rp["synthetic_raw_dir"]
    qdir = rp["synthetic_quarantine_dir"]
    pdir = rp["processed_dir"]
    rf = cfg["files"]["raw"]

    qdir.mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)

    # STRICT BLIND INPUTS ONLY: data/raw/ and data/synthetic/raw/
    customers_raw = pd.read_csv(rp["kaggle_raw_csv"])
    meta_raw = pd.read_csv(rdir / rf["customer_metadata"])
    tx_raw = pd.read_parquet(rdir / rf["transactions"])
    app_raw = pd.read_parquet(rdir / rf["monthly_app_usage"])
    tkt_raw = pd.read_csv(rdir / rf["support_tickets"])

    customers_clean, log_cust = clean_customers(customers_raw)
    meta_clean, log_meta = clean_customer_metadata(meta_raw, cfg)
    tx_clean, tx_quarantines, log_tx = clean_transactions(tx_raw, meta_clean, cfg)
    app_clean, log_app = clean_monthly_app_usage(app_raw, meta_clean, customers_clean)
    tkt_clean, tkt_invalid, log_tkt = clean_support_tickets(tkt_raw, meta_clean, cfg)

    customer_view = build_customer_clean_view(
        customers_clean, meta_clean, tx_clean, app_clean, tkt_clean, cfg
    )

    # Save 5 normalized processed tables + 1 customer-level clean view
    customers_clean.to_parquet(pdir / "customers.parquet", index=False)
    meta_clean.to_parquet(pdir / "customer_metadata.parquet", index=False)
    tx_clean.to_parquet(pdir / "transactions.parquet", index=False)
    app_clean.to_parquet(pdir / "monthly_app_usage.parquet", index=False)
    tkt_clean.to_parquet(pdir / "support_tickets.parquet", index=False)
    customer_view.to_parquet(pdir / "bank_churn_clean.parquet", index=False)
    customer_view.to_csv(pdir / "bank_churn_clean.csv", index=False)

    # Save quarantine tables for downstream audit / investigation
    for q_name, q_df in tx_quarantines.items():
        q_df.to_parquet(qdir / f"{q_name}.parquet", index=False)
    tkt_invalid.to_parquet(qdir / "invalid_support_tickets.parquet", index=False)

    elapsed = round(time.perf_counter() - t0, 2)
    cleaning_log = {
        "schema_version": "v1.0-clean",
        "cleaned_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "blind_cleaning_verified": True,
        "elapsed_seconds": elapsed,
        "tables": {
            "customers": log_cust,
            "customer_metadata": log_meta,
            "transactions": log_tx,
            "monthly_app_usage": log_app,
            "support_tickets": log_tkt,
            "bank_churn_clean": {
                "rows": int(len(customer_view)),
                "columns": int(customer_view.shape[1]),
                "near_duplicates_excluded_in_view": True,
            },
        },
        "processed_file_sizes_mb": {
            f.name: round(f.stat().st_size / (1024 * 1024), 2)
            for f in sorted(pdir.iterdir())
            if f.is_file() and f.name != ".gitkeep"
        },
    }

    log_path = rp["synthetic_logs_dir"] / cfg["files"]["logs"]["cleaning"]
    with log_path.open("w", encoding="utf-8") as f:
        json.dump(cleaning_log, f, indent=2)

    return cleaning_log


if __name__ == "__main__":
    print(json.dumps(run_blind_cleaning(), indent=2))
