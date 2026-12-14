"""Phase 1 (Stage B): Mechanism-driven raw source corruption simulator.

Reads pristine synthetic tables from data/synthetic/pristine/, simulates realistic
multi-system banking ETL incidents (without inserting artificial simulation columns
such as source_record_id into raw tables), and writes:
  - data/synthetic/raw/customer_metadata_raw.csv
  - data/synthetic/raw/transactions_raw.parquet
  - data/synthetic/raw/monthly_app_usage_raw.parquet
  - data/synthetic/raw/support_tickets_raw.csv
  - data/synthetic/logs/corruption_log.csv  (gitignored; Phase 2 benchmark ONLY)

The untouched Kaggle file (data/raw/Bank Customer Churn Prediction.csv) is NEVER modified.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data_engineering.config_loader import ensure_phase1_dirs, load_config


class CorruptionRecorder:
    """Collects structured row-level ground-truth entries for corruption_log.csv."""

    def __init__(self) -> None:
        self._rows: list[dict[str, Any]] = []

    def add(
        self,
        table_name: str,
        corrupted_pk: str,
        pristine_pk: str,
        corruption_type: str,
        incident_scenario: str,
        field_affected: str,
        original_value: Any,
        corrupted_value: Any,
    ) -> None:
        self._rows.append(
            {
                "log_id": len(self._rows) + 1,
                "table_name": table_name,
                "corrupted_pk": str(corrupted_pk),
                "pristine_pk": str(pristine_pk),
                "corruption_type": corruption_type,
                "incident_scenario": incident_scenario,
                "field_affected": field_affected,
                "original_value": "" if pd.isna(original_value) else str(original_value),
                "corrupted_value": "" if pd.isna(corrupted_value) else str(corrupted_value),
            }
        )

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self._rows)


def run_simulate_corruption(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Apply mechanism-driven banking ETL failure scenarios to copies of pristine tables."""
    cfg = cfg or load_config()
    ensure_phase1_dirs(cfg)

    seed = int(cfg["random_seed"]) + 100
    rng = np.random.default_rng(seed)

    rp = cfg["resolved_paths"]
    pdir = rp["synthetic_pristine_dir"]
    rdir = rp["synthetic_raw_dir"]
    pf = cfg["files"]["pristine"]
    rf = cfg["files"]["raw"]
    inc = cfg["corruption_incidents"]

    meta = pd.read_csv(pdir / pf["customer_metadata"])
    tx = pd.read_parquet(pdir / pf["transactions"])
    app = pd.read_parquet(pdir / pf["monthly_app_usage"])
    tkt = pd.read_csv(pdir / pf["support_tickets"])
    customers = pd.read_csv(rp["kaggle_raw_csv"], usecols=["customer_id", "tenure"])

    # Work strictly on copies; no simulation columns added to raw outputs
    meta_raw = meta.copy()
    tx_raw = tx.copy()
    app_raw = app.copy()
    tkt_raw = tkt.copy()

    # Cast integer login count to nullable Int64 in raw so NaN can be stored cleanly
    app_raw["app_login_count"] = app_raw["app_login_count"].astype("Int64")

    rec = CorruptionRecorder()
    as_of_ts = pd.Timestamp(cfg["temporal"]["as_of_timestamp"])

    # ------------------------------------------------------------------
    # INCIDENT 1: Payment Gateway Timeout & Batch Re-run (Transactions)
    #   - Exact duplicates (identical transaction_id & row values)
    #   - Ambiguous near-duplicates (new transaction_id, identical customer/
    #     amount/type/channel, timestamp +1..+5 sec)
    # ------------------------------------------------------------------
    dup_frames: list[pd.DataFrame] = []
    dup_source_ids: set[str] = set()
    max_tx_num = int(tx_raw["transaction_id"].str.slice(4).astype(int).max())
    next_retry_num = max_tx_num + 1

    for w in inc["gateway_outage_windows"]:
        w_start = pd.Timestamp(w["start"])
        w_end = pd.Timestamp(w["end"])
        label = w["label"]
        in_win = (
            (tx_raw["transaction_timestamp"] >= w_start)
            & (tx_raw["transaction_timestamp"] <= w_end)
            & (tx_raw["transaction_type"] != "refund")
            & (tx_raw["transaction_channel"].isin(["Mobile App", "Internet Banking"]))
        )
        win_idx = np.where(in_win)[0]
        if len(win_idx) == 0:
            continue

        rng.shuffle(win_idx)
        n_exact = max(1, int(len(win_idx) * 0.25))
        n_near = max(1, int(len(win_idx) * 0.20))
        exact_idx = win_idx[:n_exact]
        near_idx = win_idx[n_exact : n_exact + n_near]

        exact_rows = tx_raw.iloc[exact_idx].copy()
        dup_frames.append(exact_rows)
        dup_source_ids.update(exact_rows["transaction_id"].astype(str).tolist())
        for tx_id in exact_rows["transaction_id"].to_numpy():
            rec.add(
                table_name="transactions",
                corrupted_pk=tx_id,
                pristine_pk=tx_id,
                corruption_type="exact_duplicate",
                incident_scenario=label,
                field_affected="entire_row",
                original_value="single_record",
                corrupted_value="duplicate_record",
            )

        near_rows = tx_raw.iloc[near_idx].copy()
        new_ids: list[str] = []
        new_ts: list[pd.Timestamp] = []
        for orig_id, orig_ts in zip(near_rows["transaction_id"], near_rows["transaction_timestamp"]):
            nid = f"TXN-{next_retry_num:08d}"
            next_retry_num += 1
            offset_sec = int(rng.integers(1, 6))
            shifted_ts = min(as_of_ts, orig_ts + pd.Timedelta(seconds=offset_sec))
            new_ids.append(nid)
            new_ts.append(shifted_ts)
            rec.add(
                table_name="transactions",
                corrupted_pk=nid,
                pristine_pk=orig_id,
                corruption_type="ambiguous_near_duplicate",
                incident_scenario=label,
                field_affected="transaction_timestamp",
                original_value=orig_ts,
                corrupted_value=shifted_ts,
            )
        near_rows["transaction_id"] = pd.Series(new_ids, index=near_rows.index, dtype="string")
        near_rows["transaction_timestamp"] = pd.to_datetime(new_ts)
        dup_frames.append(near_rows)

    # ------------------------------------------------------------------
    # INCIDENT 2: Partner Feed & Legacy CRM Schema Drift (Category casing/aliases)
    # ------------------------------------------------------------------
    channel_aliases = {
        "Mobile App": ["mobile_app", "MOBILE APP", " Mobile App "],
        "Internet Banking": ["internet_banking", "INTERNET_BANKING", "web_banking"],
        "ATM": [" atm ", "atm", "ATM_TERMINAL"],
        "Branch": ["branch_office", "BRANCH", " Branch "],
    }
    # Localized to partner sync weeks (first 5 days of Feb, Jun, Nov)
    partner_sync_mask = (
        tx_raw["transaction_timestamp"].dt.month.isin([2, 6, 11])
        & (tx_raw["transaction_timestamp"].dt.day <= 5)
    )
    drift_tx_idx = np.where(partner_sync_mask)[0]
    chosen_drift_tx = rng.choice(drift_tx_idx, size=min(len(drift_tx_idx), int(len(drift_tx_idx) * 0.35)), replace=False)
    for idx in chosen_drift_tx:
        orig_ch = str(tx_raw.at[idx, "transaction_channel"])
        messy = str(rng.choice(channel_aliases[orig_ch]))
        tx_raw.at[idx, "transaction_channel"] = messy
        rec.add(
            "transactions",
            tx_raw.at[idx, "transaction_id"],
            tx_raw.at[idx, "transaction_id"],
            "inconsistent_category",
            "partner_feed_schema_drift",
            "transaction_channel",
            orig_ch,
            messy,
        )

    os_aliases = {
        "iOS": ["ios", "IOS", " iOS "],
        "Android": ["android", "ANDROID", "Android "],
        "Web Only": ["web_only", "WEB ONLY", "web only"],
    }
    chosen_os_idx = rng.choice(len(meta_raw), size=140, replace=False)
    for idx in chosen_os_idx:
        orig_os = str(meta_raw.at[idx, "device_os"])
        messy = str(rng.choice(os_aliases[orig_os]))
        meta_raw.at[idx, "device_os"] = messy
        rec.add(
            "customer_metadata",
            meta_raw.at[idx, "customer_id"],
            meta_raw.at[idx, "customer_id"],
            "inconsistent_category",
            "legacy_crm_device_export",
            "device_os",
            orig_os,
            messy,
        )

    cat_aliases = {
        "App Technical Issue": ["app_technical_issue", "APP TECHNICAL ISSUE"],
        "Card & Payment": ["card & payment ", "CARD_PAYMENT"],
        "Fee Dispute": ["fee_dispute", "FEE DISPUTE"],
        "Transfer Delay": ["transfer_delay", "Transfer Delay "],
        "Account Access": ["account_access", "ACCOUNT ACCESS"],
        "General Inquiry": ["general_inquiry", "GENERAL INQUIRY"],
    }
    chosen_cat_idx = rng.choice(len(tkt_raw), size=min(len(tkt_raw), 210), replace=False)
    for idx in chosen_cat_idx:
        orig_cat = str(tkt_raw.at[idx, "issue_category"])
        messy = str(rng.choice(cat_aliases[orig_cat]))
        tkt_raw.at[idx, "issue_category"] = messy
        rec.add(
            "support_tickets",
            tkt_raw.at[idx, "ticket_id"],
            tkt_raw.at[idx, "ticket_id"],
            "inconsistent_category",
            "legacy_crm_category_drift",
            "issue_category",
            orig_cat,
            messy,
        )

    # ------------------------------------------------------------------
    # INCIDENT 3: Telemetry SDK Bug & Feed Dropout (Corrupted Missing Values)
    #   Structural nulls (avg_session_duration_sec where login=0;
    #   resolution_hours where status=Open) are strictly untouched.
    # ------------------------------------------------------------------
    # 3a. Android SDK v4.2 bug in 2025-07 drops app_login_count to NULL
    android_cids = set(meta.loc[meta["device_os"] == "Android", "customer_id"].to_numpy())
    sdk_mask = (app_raw["month"] == inc["android_sdk_bug_month"]) & (app_raw["customer_id"].isin(android_cids))
    sdk_idx = np.where(sdk_mask)[0]
    chosen_sdk_idx = rng.choice(sdk_idx, size=int(len(sdk_idx) * 0.18), replace=False)
    for idx in chosen_sdk_idx:
        orig_val = int(app_raw.at[idx, "app_login_count"])
        pk = f"{app_raw.at[idx, 'customer_id']}|{app_raw.at[idx, 'month']}"
        app_raw.at[idx, "app_login_count"] = pd.NA
        rec.add(
            "monthly_app_usage",
            pk,
            pk,
            "corrupted_missing_value",
            "android_sdk_2025_07_telemetry_dropout",
            "app_login_count",
            orig_val,
            pd.NA,
        )

    # 3b. Partner channel feed outage on specific dates drops transaction_channel to NULL
    tx_date_str = tx_raw["transaction_timestamp"].dt.strftime("%Y-%m-%d")
    outage_mask = tx_date_str.isin(inc["partner_channel_outage_dates"]) & tx_raw["transaction_channel"].isin(
        cfg["enums"]["transaction_channels"]
    )
    outage_idx = np.where(outage_mask)[0]
    chosen_ch_null = rng.choice(outage_idx, size=int(len(outage_idx) * 0.25), replace=False)
    for idx in chosen_ch_null:
        orig_ch = str(tx_raw.at[idx, "transaction_channel"])
        tx_raw.at[idx, "transaction_channel"] = pd.NA
        rec.add(
            "transactions",
            tx_raw.at[idx, "transaction_id"],
            tx_raw.at[idx, "transaction_id"],
            "corrupted_missing_value",
            "partner_channel_feed_outage",
            "transaction_channel",
            orig_ch,
            pd.NA,
        )

    # 3c. Legacy CRM import leaves issue_category NULL on a subset of clean-label tickets
    clean_tkt_idx = np.where(tkt_raw["issue_category"].isin(cfg["enums"]["issue_categories"]))[0]
    chosen_tkt_null = rng.choice(clean_tkt_idx, size=min(len(clean_tkt_idx), 165), replace=False)
    for idx in chosen_tkt_null:
        orig_cat = str(tkt_raw.at[idx, "issue_category"])
        tkt_raw.at[idx, "issue_category"] = pd.NA
        rec.add(
            "support_tickets",
            tkt_raw.at[idx, "ticket_id"],
            tkt_raw.at[idx, "ticket_id"],
            "corrupted_missing_value",
            "legacy_crm_missing_category_import",
            "issue_category",
            orig_cat,
            pd.NA,
        )

    # 3d. Rare missing device_os in customer_metadata
    clean_os_idx = np.where(meta_raw["device_os"].isin(cfg["enums"]["device_os"]))[0]
    chosen_os_null = rng.choice(clean_os_idx, size=32, replace=False)
    for idx in chosen_os_null:
        orig_os = str(meta_raw.at[idx, "device_os"])
        meta_raw.at[idx, "device_os"] = pd.NA
        rec.add(
            "customer_metadata",
            meta_raw.at[idx, "customer_id"],
            meta_raw.at[idx, "customer_id"],
            "corrupted_missing_value",
            "onboarding_metadata_sync_gap",
            "device_os",
            orig_os,
            pd.NA,
        )

    # ------------------------------------------------------------------
    # INCIDENT 4: Sign-Flip & Negative Counter ETL Bugs (Invalid Values)
    #   Valid negative refunds are NEVER altered.
    #   Deliberately include ~30 parent purchases with linked refunds so
    #   Phase 2 orphan/dependent refund detection is rigorously tested.
    # ------------------------------------------------------------------
    refund_parent_ids = set(tx_raw.loc[tx_raw["transaction_type"] == "refund", "related_transaction_id"].dropna())
    parent_purchase_idx = np.where(
        tx_raw["transaction_id"].isin(refund_parent_ids) & (~tx_raw["transaction_id"].isin(dup_source_ids))
    )[0]
    chosen_parent_corrupt = rng.choice(parent_purchase_idx, size=min(len(parent_purchase_idx), 30), replace=False)
    parent_corrupt_set = set(chosen_parent_corrupt.tolist())

    sf_mask = (
        tx_date_str.isin(inc["sign_flip_batch_dates"])
        & (tx_raw["transaction_type"] != "refund")
        & (~tx_raw["transaction_id"].isin(refund_parent_ids))
        & (~tx_raw["transaction_id"].isin(dup_source_ids))
    )
    sf_idx = np.where(sf_mask)[0]
    chosen_sf_idx = rng.choice(sf_idx, size=min(len(sf_idx), 320), replace=False)
    all_amt_corrupt_idx = np.concatenate([chosen_sf_idx, chosen_parent_corrupt])

    for i_pos, idx in enumerate(all_amt_corrupt_idx):
        orig_amt = float(tx_raw.at[idx, "transaction_amount"])
        is_zero_bug = (i_pos % 5 == 0)
        new_amt = 0.0 if is_zero_bug else -abs(orig_amt)
        scenario = (
            "sign_flip_bug_on_refunded_parent_purchase"
            if int(idx) in parent_corrupt_set
            else "core_ledger_sign_flip_batch_bug"
        )
        tx_raw.at[idx, "transaction_amount"] = new_amt
        rec.add(
            "transactions",
            tx_raw.at[idx, "transaction_id"],
            tx_raw.at[idx, "transaction_id"],
            "invalid_non_refund_amount",
            scenario,
            "transaction_amount",
            orig_amt,
            new_amt,
        )

    # Negative app_login_count integer underflow in 2025-08
    aug_idx = np.where((app_raw["month"] == "2025-08") & app_raw["app_login_count"].notna())[0]
    chosen_neg_login = rng.choice(aug_idx, size=min(len(aug_idx), 85), replace=False)
    for idx in chosen_neg_login:
        orig_val = int(app_raw.at[idx, "app_login_count"])
        new_val = -int(rng.integers(1, 6))
        pk = f"{app_raw.at[idx, 'customer_id']}|{app_raw.at[idx, 'month']}"
        app_raw.at[idx, "app_login_count"] = new_val
        rec.add(
            "monthly_app_usage",
            pk,
            pk,
            "invalid_negative_count",
            "telemetry_counter_underflow_2025_08",
            "app_login_count",
            orig_val,
            new_val,
        )

    # Negative resolution_hours on Resolved tickets (never touch Open structural nulls)
    resolved_idx = np.where(tkt_raw["resolution_status"] == "Resolved")[0]
    chosen_neg_hrs = rng.choice(resolved_idx, size=min(len(resolved_idx), 35), replace=False)
    for idx in chosen_neg_hrs:
        orig_h = float(tkt_raw.at[idx, "resolution_hours"])
        new_h = -round(float(rng.uniform(1.0, 24.0)), 1)
        tkt_raw.at[idx, "resolution_hours"] = new_h
        rec.add(
            "support_tickets",
            tkt_raw.at[idx, "ticket_id"],
            tkt_raw.at[idx, "ticket_id"],
            "invalid_negative_duration",
            "crm_timezone_subtraction_bug",
            "resolution_hours",
            orig_h,
            new_h,
        )

    # ------------------------------------------------------------------
    # INCIDENT 5: Clock-Skew / Timezone Temporal Violations
    #   - Post-cutoff timestamps spilling into 2026-01
    #   - Pre-opening timestamps before account_open_date (tenure == 0)
    # ------------------------------------------------------------------
    # 5a. Post-cutoff transactions on 2025-12-30 shifted into 2026-01
    dec30_mask = (tx_date_str == "2025-12-30") & (tx_raw["transaction_type"] != "refund") & (~tx_raw["transaction_id"].isin(refund_parent_ids))
    dec30_idx = np.where(dec30_mask)[0]
    chosen_future_tx = rng.choice(dec30_idx, size=min(len(dec30_idx), 120), replace=False)
    for idx in chosen_future_tx:
        orig_ts = tx_raw.at[idx, "transaction_timestamp"]
        shifted_ts = orig_ts + pd.Timedelta(days=int(rng.integers(3, 11)))
        tx_raw.at[idx, "transaction_timestamp"] = shifted_ts
        rec.add(
            "transactions",
            tx_raw.at[idx, "transaction_id"],
            tx_raw.at[idx, "transaction_id"],
            "temporal_post_cutoff_violation",
            "clock_skew_future_batch",
            "transaction_timestamp",
            orig_ts,
            shifted_ts,
        )

    # 5b. Pre-opening transactions for tenure == 0 customers
    t0_cids = set(customers.loc[customers["tenure"] == 0, "customer_id"].to_numpy())
    open_date_map = dict(zip(meta["customer_id"], pd.to_datetime(meta["account_open_date"])))
    t0_tx_mask = (
        tx_raw["customer_id"].isin(t0_cids)
        & (tx_raw["transaction_type"] != "refund")
        & (~tx_raw["transaction_id"].isin(refund_parent_ids))
        & (~tx_raw["transaction_id"].isin(dup_source_ids))
    )
    t0_tx_idx = np.where(t0_tx_mask)[0]
    chosen_pre_tx = rng.choice(t0_tx_idx, size=min(len(t0_tx_idx), 60), replace=False)
    for idx in chosen_pre_tx:
        cid = int(tx_raw.at[idx, "customer_id"])
        od = open_date_map[cid]
        orig_ts = tx_raw.at[idx, "transaction_timestamp"]
        shifted_ts = od - pd.Timedelta(days=int(rng.integers(5, 35))) + pd.Timedelta(hours=10)
        tx_raw.at[idx, "transaction_timestamp"] = shifted_ts
        rec.add(
            "transactions",
            tx_raw.at[idx, "transaction_id"],
            tx_raw.at[idx, "transaction_id"],
            "temporal_pre_opening_violation",
            "clock_skew_pre_onboarding_batch",
            "transaction_timestamp",
            orig_ts,
            shifted_ts,
        )

    # 5c. Temporal violations on support_tickets (future + pre-opening)
    late_tkt_idx = np.where(tkt_raw["ticket_date"] >= "2025-12-26")[0]
    chosen_future_tkt = rng.choice(late_tkt_idx, size=min(len(late_tkt_idx), 15), replace=False)
    for idx in chosen_future_tkt:
        orig_d = str(tkt_raw.at[idx, "ticket_date"])
        new_d = (pd.Timestamp(orig_d) + pd.Timedelta(days=int(rng.integers(7, 15)))).strftime("%Y-%m-%d")
        tkt_raw.at[idx, "ticket_date"] = new_d
        rec.add(
            "support_tickets",
            tkt_raw.at[idx, "ticket_id"],
            tkt_raw.at[idx, "ticket_id"],
            "temporal_post_cutoff_violation",
            "crm_clock_skew_future_batch",
            "ticket_date",
            orig_d,
            new_d,
        )

    t0_tkt_idx = np.where(tkt_raw["customer_id"].isin(t0_cids))[0]
    chosen_pre_tkt = rng.choice(t0_tkt_idx, size=min(len(t0_tkt_idx), 12), replace=False)
    for idx in chosen_pre_tkt:
        cid = int(tkt_raw.at[idx, "customer_id"])
        od = open_date_map[cid]
        orig_d = str(tkt_raw.at[idx, "ticket_date"])
        new_d = (od - pd.Timedelta(days=int(rng.integers(5, 30)))).strftime("%Y-%m-%d")
        tkt_raw.at[idx, "ticket_date"] = new_d
        rec.add(
            "support_tickets",
            tkt_raw.at[idx, "ticket_id"],
            tkt_raw.at[idx, "ticket_id"],
            "temporal_pre_opening_violation",
            "crm_clock_skew_pre_onboarding",
            "ticket_date",
            orig_d,
            new_d,
        )

    # Append duplicate transaction frames and preserve natural order
    if dup_frames:
        tx_raw = pd.concat([tx_raw, *dup_frames], ignore_index=True)

    # Write raw synthetic files (NO source_record_id column!)
    meta_raw.to_csv(rdir / rf["customer_metadata"], index=False)
    tx_raw.to_parquet(rdir / rf["transactions"], index=False)
    app_raw.to_parquet(rdir / rf["monthly_app_usage"], index=False)
    tkt_raw.to_csv(rdir / rf["support_tickets"], index=False)

    # Write restricted row-level corruption log (gitignored; Phase 2 evaluation ONLY)
    corr_df = rec.to_dataframe()
    corr_path = rp["synthetic_logs_dir"] / cfg["files"]["logs"]["corruption"]
    corr_df.to_csv(corr_path, index=False)

    summary = {
        "total_logged_corruptions": int(len(corr_df)),
        "by_table_and_type": (
            corr_df.groupby(["table_name", "corruption_type"]).size().reset_index(name="count").to_dict(orient="records")
        ),
        "raw_row_counts": {
            "customer_metadata_raw": int(len(meta_raw)),
            "transactions_raw": int(len(tx_raw)),
            "monthly_app_usage_raw": int(len(app_raw)),
            "support_tickets_raw": int(len(tkt_raw)),
        },
    }
    return summary


if __name__ == "__main__":
    import json
    print(json.dumps(run_simulate_corruption(), indent=2))
