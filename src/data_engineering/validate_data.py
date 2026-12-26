"""Phase 1 (and extensible Phase 2) schema, integrity, temporal, and anti-leakage validator.

Validates:
  1. Untouched Kaggle base dataset integrity.
  2. Hard structural, referential, temporal, refund, Web Only, and structural-null
     invariants on pristine synthetic tables (0 violations required).
  3. Feature-level leakage diagnostics (KS-statistic, mutual information, univariate
     decision-stump check) and multi-seed baseline diagnostics (seeds 42, 123, 2026)
     strictly for transparent interpretation — NO arbitrary mandatory AUC thresholds.
  4. Raw synthetic layer separation checks (no artificial simulation columns such as
     source_record_id; confirms presence of realistic raw anomalies for Module 2 EDA).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data_engineering.config_loader import load_config
from src.data_engineering.generate_data import sha256_file


def _check_pristine_hard_invariants(
    customers: pd.DataFrame,
    meta: pd.DataFrame,
    tx: pd.DataFrame,
    app: pd.DataFrame,
    tkt: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run hard structural, referential, temporal, and business-rule invariant checks."""
    checks: dict[str, dict[str, Any]] = {}
    as_of_ts = pd.Timestamp(cfg["temporal"]["as_of_timestamp"])
    obs_start = pd.Timestamp(cfg["temporal"]["observation_start"])
    obs_year = int(cfg["temporal"]["observation_start"][:4])
    t0_max = pd.Timestamp(cfg["temporal"]["tenure_zero_open_max"])

    cust_ids = set(customers["customer_id"].to_numpy())
    meta_dates = pd.to_datetime(meta["account_open_date"])

    # 1. Primary Key & 1-to-1 checks
    checks["pk_customer_metadata_unique_1to1"] = {
        "violations": int(
            meta["customer_id"].duplicated().sum()
            + abs(len(meta) - len(customers))
            + len(set(meta["customer_id"]) ^ cust_ids)
        ),
    }
    checks["pk_transactions_unique"] = {"violations": int(tx["transaction_id"].duplicated().sum())}
    checks["pk_monthly_app_usage_unique"] = {
        "violations": int(app.duplicated(subset=["customer_id", "month"]).sum())
    }
    checks["pk_support_tickets_unique"] = {"violations": int(tkt["ticket_id"].duplicated().sum())}

    # 2. Foreign key customer_id integrity
    checks["fk_transactions_customer_id"] = {"violations": int((~tx["customer_id"].isin(cust_ids)).sum())}
    checks["fk_app_usage_customer_id"] = {"violations": int((~app["customer_id"].isin(cust_ids)).sum())}
    checks["fk_tickets_customer_id"] = {"violations": int((~tkt["customer_id"].isin(cust_ids)).sum())}

    # 3. Exact calendar-year account_open_date consistency with tenure
    cm = customers[["customer_id", "tenure", "country"]].merge(meta, on="customer_id", how="inner")
    cm["open_dt"] = pd.to_datetime(cm["account_open_date"])
    t0 = cm["tenure"] == 0
    bad_t0 = ((cm.loc[t0, "open_dt"] < obs_start) | (cm.loc[t0, "open_dt"] > t0_max)).sum()
    tpos = cm.loc[~t0]
    expected_yr = obs_year - tpos["tenure"]
    bad_tpos = (tpos["open_dt"].dt.year != expected_yr).sum()
    checks["account_open_date_matches_tenure"] = {"violations": int(bad_t0 + bad_tpos)}

    # 4. Branch region mapped strictly to country
    bad_region = 0
    for country, spec in cfg["regions_by_country"].items():
        sub = cm.loc[cm["country"] == country, "branch_region"]
        bad_region += int((~sub.isin(spec["names"])).sum())
    checks["branch_region_matches_country"] = {"violations": bad_region}

    # 5. Canonical enums & zero unexpected nulls
    checks["enum_device_os"] = {"violations": int((~meta["device_os"].isin(cfg["enums"]["device_os"])).sum())}
    checks["enum_transaction_type"] = {
        "violations": int((~tx["transaction_type"].isin(cfg["enums"]["transaction_types"])).sum())
    }
    checks["enum_transaction_channel"] = {
        "violations": int((~tx["transaction_channel"].isin(cfg["enums"]["transaction_channels"])).sum())
    }
    checks["enum_issue_category"] = {
        "violations": int((~tkt["issue_category"].isin(cfg["enums"]["issue_categories"])).sum())
    }
    checks["enum_resolution_status"] = {
        "violations": int((~tkt["resolution_status"].isin(cfg["enums"]["resolution_statuses"])).sum())
    }

    # 6. Temporal upper and lower bounds (no post-cutoff, no pre-opening)
    open_map = pd.Series(meta_dates.to_numpy(), index=meta["customer_id"].to_numpy())
    tx_open = tx["customer_id"].map(open_map)
    tx_lower = tx_open.clip(lower=obs_start)
    checks["temporal_transactions_bounds"] = {
        "violations": int(
            ((tx["transaction_timestamp"] > as_of_ts) | (tx["transaction_timestamp"] < tx_lower)).sum()
        )
    }

    tkt_dt = pd.to_datetime(tkt["ticket_date"])
    tkt_open = tkt["customer_id"].map(open_map)
    tkt_lower = tkt_open.clip(lower=obs_start)
    checks["temporal_tickets_bounds"] = {
        "violations": int(((tkt_dt > pd.Timestamp(cfg["temporal"]["observation_end"])) | (tkt_dt < tkt_lower)).sum())
    }

    # 7. Exact eligible-month panel completeness in monthly_app_usage
    expected_months_per_cust = np.where(
        meta_dates.dt.year == obs_year,
        13 - meta_dates.dt.month,
        12,
    )
    expected_panel_rows = int(expected_months_per_cust.sum())
    open_month_map = pd.Series(
        np.where(meta_dates.dt.year == obs_year, meta_dates.dt.strftime("%Y-%m"), f"{obs_year}-01"),
        index=meta["customer_id"].to_numpy(),
    )
    app_min_m = app["customer_id"].map(open_month_map)
    bad_app_m = ((app["month"] < app_min_m) | (app["month"] > f"{obs_year}-12")).sum()
    checks["eligible_month_panel_completeness"] = {
        "violations": int(abs(len(app) - expected_panel_rows) + bad_app_m),
        "expected_rows": expected_panel_rows,
        "actual_rows": int(len(app)),
    }

    # 8. Web Only & ATM deterministic business rules
    web_only_cids = set(meta.loc[meta["device_os"] == "Web Only", "customer_id"].to_numpy())
    bad_web_tx = ((tx["customer_id"].isin(web_only_cids)) & (tx["transaction_channel"] == "Mobile App")).sum()
    web_app = app.loc[app["customer_id"].isin(web_only_cids)]
    bad_web_app = (
        (web_app["app_login_count"] != 0)
        | (web_app["failed_login_count"] != 0)
        | (web_app["avg_session_duration_sec"].notna())
    ).sum()
    checks["web_only_business_rules"] = {"violations": int(bad_web_tx + bad_web_app)}

    bad_atm = ((tx["transaction_type"] == "atm_withdrawal") & (tx["transaction_channel"] != "ATM")).sum()
    checks["atm_withdrawal_strictly_atm_channel"] = {"violations": int(bad_atm)}

    # 9. Transaction amount sign rules & refund referential/cap integrity
    is_ref = tx["transaction_type"] == "refund"
    bad_non_ref_amt = (tx.loc[~is_ref, "transaction_amount"] <= 0.0).sum()
    bad_ref_amt = (tx.loc[is_ref, "transaction_amount"] >= 0.0).sum()
    bad_non_ref_rel = tx.loc[~is_ref, "related_transaction_id"].notna().sum()
    bad_ref_rel_null = tx.loc[is_ref, "related_transaction_id"].isna().sum()
    checks["transaction_amount_sign_and_null_rules"] = {
        "violations": int(bad_non_ref_amt + bad_ref_amt + bad_non_ref_rel + bad_ref_rel_null)
    }

    parents = tx.loc[
        tx["transaction_type"] == "purchase",
        ["transaction_id", "customer_id", "transaction_timestamp", "transaction_amount"],
    ].rename(
        columns={
            "transaction_id": "related_transaction_id",
            "customer_id": "parent_customer_id",
            "transaction_timestamp": "parent_ts",
            "transaction_amount": "parent_amount",
        }
    )
    refs = tx.loc[is_ref].merge(parents, on="related_transaction_id", how="left")
    orphan_ref = refs["parent_customer_id"].isna().sum()
    wrong_cust_ref = (refs["customer_id"] != refs["parent_customer_id"]).sum()
    bad_ref_ts = (refs["transaction_timestamp"] <= refs["parent_ts"]).sum()
    cum_ref = refs.groupby("related_transaction_id", as_index=False).agg(
        total_ref_abs=("transaction_amount", lambda s: float(np.abs(s).sum())),
        parent_amount=("parent_amount", "first"),
    )
    exceed_cap = (cum_ref["total_ref_abs"] > cum_ref["parent_amount"] + 1e-6).sum()
    checks["refund_referential_temporal_and_cap_integrity"] = {
        "violations": int(orphan_ref + wrong_cust_ref + bad_ref_ts + exceed_cap),
        "refund_count": int(len(refs)),
    }

    # 10. Integer non-negative counts & structural nulls
    bad_counts = (
        (app["app_login_count"] < 0)
        | (app["failed_login_count"] < 0)
        | app["app_login_count"].isna()
        | app["failed_login_count"].isna()
    ).sum()
    bad_app_nulls = (
        ((app["app_login_count"] == 0) & app["avg_session_duration_sec"].notna())
        | ((app["app_login_count"] > 0) & app["avg_session_duration_sec"].isna())
    ).sum()
    bad_tkt_nulls = (
        ((tkt["resolution_status"] == "Open") & tkt["resolution_hours"].notna())
        | ((tkt["resolution_status"] != "Open") & tkt["resolution_hours"].isna())
        | (tkt["resolution_hours"].fillna(1.0) <= 0.0)
    ).sum()
    checks["counts_and_structural_nulls"] = {"violations": int(bad_counts + bad_app_nulls + bad_tkt_nulls)}

    total_violations = sum(v["violations"] for v in checks.values())
    return {
        "passed": total_violations == 0,
        "total_violations": int(total_violations),
        "checks": checks,
    }


def _build_diagnostic_features(
    customers: pd.DataFrame,
    meta: pd.DataFrame,
    tx: pd.DataFrame,
    app: pd.DataFrame,
    tkt: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Build simple customer-level behavioral aggregates strictly for Phase 1 anti-leakage diagnostics."""
    as_of_ts = pd.Timestamp(cfg["temporal"]["as_of_timestamp"])
    tx_c = tx.copy()
    tx_c["month_num"] = tx_c["transaction_timestamp"].dt.month

    non_ref = tx_c.loc[tx_c["transaction_type"] != "refund"].copy()
    non_ref["is_q4"] = (non_ref["month_num"] >= 10).astype(np.int32)
    non_ref["is_q1q3"] = (non_ref["month_num"] <= 9).astype(np.int32)
    non_ref["is_mob"] = (non_ref["transaction_channel"] == "Mobile App").astype(np.float64)

    purchases = tx_c.loc[tx_c["transaction_type"] == "purchase"]
    refunds = tx_c.loc[tx_c["transaction_type"] == "refund"]
    deposits = tx_c.loc[tx_c["transaction_type"] == "deposit"]

    tx_agg = non_ref.groupby("customer_id").agg(
        tx_count_12m=("transaction_id", "count"),
        tx_count_q4=("is_q4", "sum"),
        tx_count_q1q3=("is_q1q3", "sum"),
        last_tx_ts=("transaction_timestamp", "max"),
        mobile_tx_share=("is_mob", "mean"),
    )
    tx_agg["recency_days"] = (as_of_ts - tx_agg["last_tx_ts"]).dt.total_seconds() / 86400.0
    tx_agg = tx_agg.drop(columns=["last_tx_ts"])

    purch_agg = purchases.groupby("customer_id")["transaction_amount"].sum().rename("gross_purchase_amount")
    ref_agg = refunds.groupby("customer_id")["transaction_amount"].sum().rename("total_refund_amount")
    dep_agg = deposits.groupby("customer_id")["transaction_amount"].sum().rename("total_deposit_inflow")

    app_c = app.copy()
    app_c["month_num"] = app_c["month"].str.slice(5, 7).astype(int)
    app_c["logins_q4"] = np.where(app_c["month_num"] >= 10, app_c["app_login_count"], 0)
    app_c["logins_q1q3"] = np.where(app_c["month_num"] <= 9, app_c["app_login_count"], 0)
    app_agg = app_c.groupby("customer_id").agg(
        eligible_months=("month", "count"),
        app_logins_12m=("app_login_count", "sum"),
        app_logins_q4=("logins_q4", "sum"),
        app_logins_q1q3=("logins_q1q3", "sum"),
        failed_logins_12m=("failed_login_count", "sum"),
    )

    tkt_agg = tkt.groupby("customer_id").agg(ticket_count_12m=("ticket_id", "count"))

    df = customers.merge(meta[["customer_id", "device_os"]], on="customer_id", how="left")
    df = df.merge(tx_agg, on="customer_id", how="left")
    df = df.merge(purch_agg, on="customer_id", how="left")
    df = df.merge(ref_agg, on="customer_id", how="left")
    df = df.merge(dep_agg, on="customer_id", how="left")
    df = df.merge(app_agg, on="customer_id", how="left")
    df = df.merge(tkt_agg, on="customer_id", how="left")

    zero_cols = [
        "tx_count_12m", "tx_count_q4", "tx_count_q1q3", "mobile_tx_share",
        "gross_purchase_amount", "total_refund_amount", "total_deposit_inflow",
        "app_logins_12m", "app_logins_q4", "app_logins_q1q3", "failed_logins_12m",
        "ticket_count_12m",
    ]
    for col in zero_cols:
        df[col] = df[col].fillna(0.0)
    df["recency_days"] = df["recency_days"].fillna(365.0)
    df["net_spending"] = df["gross_purchase_amount"] + df["total_refund_amount"]
    df["tx_q4_ratio"] = df["tx_count_q4"] / (df["tx_count_12m"] + 1.0)
    df["login_q4_ratio"] = df["app_logins_q4"] / (df["app_logins_12m"] + 1.0)
    return df


def _run_anti_leakage_diagnostics(diag_df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run feature-level diagnostics and multi-seed baselines (diagnostic ONLY, no AUC targets)."""
    y = diag_df["churn"].to_numpy(dtype=int)

    kaggle_num = ["credit_score", "age", "tenure", "balance", "products_number", "credit_card", "active_member", "estimated_salary"]
    kaggle_cat = ["country", "gender"]
    synth_num = [
        "tx_count_12m", "tx_count_q4", "tx_q4_ratio", "recency_days", "mobile_tx_share",
        "gross_purchase_amount", "total_refund_amount", "net_spending", "total_deposit_inflow",
        "app_logins_12m", "app_logins_q4", "login_q4_ratio", "failed_logins_12m", "ticket_count_12m",
    ]
    synth_cat = ["device_os"]

    # 1. Feature-level univariate diagnostics (KS, MI, 1-split stump AUC)
    X_synth_num = diag_df[synth_num].to_numpy(dtype=float)
    mi_scores = mutual_info_classif(X_synth_num, y, random_state=int(cfg["random_seed"]))

    feature_diag: list[dict[str, Any]] = []
    for i, col in enumerate(synth_num):
        vals = diag_df[col].to_numpy(dtype=float)
        ks_stat, ks_p = ks_2samp(vals[y == 0], vals[y == 1])
        stump = DecisionTreeClassifier(max_depth=1, random_state=42)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        stump_prob = cross_val_predict(stump, vals.reshape(-1, 1), y, cv=cv, method="predict_proba")[:, 1]
        feature_diag.append(
            {
                "feature": col,
                "mean_non_churn": round(float(vals[y == 0].mean()), 3),
                "mean_churn": round(float(vals[y == 1].mean()), 3),
                "ks_statistic": round(float(ks_stat), 4),
                "ks_pvalue": float(f"{ks_p:.3e}"),
                "mutual_info": round(float(mi_scores[i]), 4),
                "depth1_stump_auc": round(float(roc_auc_score(y, stump_prob)), 4),
            }
        )

    # 2. Multi-seed baseline models across 3 feature sets (strictly diagnostic)
    seeds = [int(s) for s in cfg["diagnostic_seeds"]]
    feature_sets = {
        "kaggle_only": (kaggle_num, kaggle_cat),
        "synthetic_only": (synth_num, synth_cat),
        "combined": (kaggle_num + synth_num, kaggle_cat + synth_cat),
    }

    baselines: dict[str, dict[str, Any]] = {}
    for fs_name, (num_cols, cat_cols) in feature_sets.items():
        lr_aucs, lr_f1s = [], []
        dt_aucs, dt_f1s = [], []
        X_sub = diag_df[num_cols + cat_cols]

        for s in seeds:
            pre = ColumnTransformer(
                transformers=[
                    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                ]
            )
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)

            lr_pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000, random_state=s))])
            lr_prob = cross_val_predict(lr_pipe, X_sub, y, cv=cv, method="predict_proba")[:, 1]
            lr_aucs.append(float(roc_auc_score(y, lr_prob)))
            lr_f1s.append(float(f1_score(y, (lr_prob >= 0.5).astype(int))))

            dt_pipe = Pipeline([("pre", pre), ("clf", DecisionTreeClassifier(max_depth=4, random_state=s))])
            dt_prob = cross_val_predict(dt_pipe, X_sub, y, cv=cv, method="predict_proba")[:, 1]
            dt_aucs.append(float(roc_auc_score(y, dt_prob)))
            dt_f1s.append(float(f1_score(y, (dt_prob >= 0.5).astype(int))))

        baselines[fs_name] = {
            "seeds": seeds,
            "logistic_regression": {
                "roc_auc_mean": round(float(np.mean(lr_aucs)), 4),
                "roc_auc_std": round(float(np.std(lr_aucs)), 4),
                "f1_mean": round(float(np.mean(lr_f1s)), 4),
            },
            "decision_tree_depth4": {
                "roc_auc_mean": round(float(np.mean(dt_aucs)), 4),
                "roc_auc_std": round(float(np.std(dt_aucs)), 4),
                "f1_mean": round(float(np.mean(dt_f1s)), 4),
            },
        }

    return {
        "note": (
            "Diagnostic output only (no mandatory AUC target thresholds). "
            "Synthetic behavior is backward-conditioned on the static Kaggle churn label; "
            "Q1 2026 is a hypothetical prediction horizon, not verified future churn ground truth."
        ),
        "feature_level_diagnostics": feature_diag,
        "multi_seed_baselines": baselines,
    }


def _check_raw_layer_separation(cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify raw synthetic files contain no simulation metadata columns and capture raw issues."""
    rp = cfg["resolved_paths"]
    rdir = rp["synthetic_raw_dir"]
    rf = cfg["files"]["raw"]

    meta_raw = pd.read_csv(rdir / rf["customer_metadata"])
    tx_raw = pd.read_parquet(rdir / rf["transactions"])
    app_raw = pd.read_parquet(rdir / rf["monthly_app_usage"])
    tkt_raw = pd.read_csv(rdir / rf["support_tickets"])

    forbidden = {"source_record_id", "is_suspected_duplicate"}
    forbidden_found = {}
    for name, df in (
        ("customer_metadata_raw", meta_raw),
        ("transactions_raw", tx_raw),
        ("monthly_app_usage_raw", app_raw),
        ("support_tickets_raw", tkt_raw),
    ):
        overlap = sorted(forbidden.intersection(df.columns))
        if overlap:
            forbidden_found[name] = overlap

    as_of_ts = pd.Timestamp(cfg["temporal"]["as_of_timestamp"])
    return {
        "passed": len(forbidden_found) == 0,
        "forbidden_simulation_columns_found": forbidden_found,
        "raw_anomaly_smoke_counts": {
            "transactions_exact_dup_ids": int(tx_raw["transaction_id"].duplicated().sum()),
            "transactions_missing_channel": int(tx_raw["transaction_channel"].isna().sum()),
            "transactions_non_canonical_channel": int(
                tx_raw["transaction_channel"].dropna().isin(cfg["enums"]["transaction_channels"]).eq(False).sum()
            ),
            "transactions_invalid_non_refund_amount": int(
                ((tx_raw["transaction_type"] != "refund") & (tx_raw["transaction_amount"] <= 0)).sum()
            ),
            "transactions_post_cutoff_timestamps": int((tx_raw["transaction_timestamp"] > as_of_ts).sum()),
            "app_usage_missing_login_count": int(app_raw["app_login_count"].isna().sum()),
            "app_usage_negative_login_count": int((app_raw["app_login_count"].fillna(0) < 0).sum()),
            "tickets_missing_issue_category": int(tkt_raw["issue_category"].isna().sum()),
            "tickets_negative_resolution_hours": int((tkt_raw["resolution_hours"].fillna(1.0) < 0).sum()),
        },
        "file_sizes_mb": {
            fname: round((rdir / fname).stat().st_size / (1024 * 1024), 2)
            for fname in rf.values()
        },
    }


def run_phase1_validation(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run full Phase 1 validation on Kaggle base, pristine tables, and raw separation."""
    cfg = cfg or load_config()
    rp = cfg["resolved_paths"]
    pdir = rp["synthetic_pristine_dir"]
    pf = cfg["files"]["pristine"]

    kaggle_path = rp["kaggle_raw_csv"]
    customers = pd.read_csv(kaggle_path)
    meta = pd.read_csv(pdir / pf["customer_metadata"])
    tx = pd.read_parquet(pdir / pf["transactions"])
    app = pd.read_parquet(pdir / pf["monthly_app_usage"])
    tkt = pd.read_csv(pdir / pf["support_tickets"])

    kaggle_audit = {
        "path": cfg["paths"]["kaggle_raw_csv"],
        "sha256": sha256_file(kaggle_path),
        "rows": int(len(customers)),
        "columns": int(customers.shape[1]),
        "missing_values_total": int(customers.isna().sum().sum()),
        "duplicate_rows": int(customers.duplicated().sum()),
        "negative_balance_count": int((customers["balance"] < 0).sum()),
        "zero_balance_count": int((customers["balance"] == 0).sum()),
        "age_min": int(customers["age"].min()),
        "age_max": int(customers["age"].max()),
        "estimated_salary_below_100_count": int((customers["estimated_salary"] < 100).sum()),
        "tenure_zero_count": int((customers["tenure"] == 0).sum()),
        "churn_rate": round(float(customers["churn"].mean()), 4),
    }

    invariants = _check_pristine_hard_invariants(customers, meta, tx, app, tkt, cfg)
    diag_df = _build_diagnostic_features(customers, meta, tx, app, tkt, cfg)
    diagnostics = _run_anti_leakage_diagnostics(diag_df, cfg)
    raw_checks = _check_raw_layer_separation(cfg)

    report = {
        "schema_version": cfg["schema_version"],
        "validated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "phase": 1,
        "overall_passed": bool(invariants["passed"] and raw_checks["passed"]),
        "kaggle_base_audit": kaggle_audit,
        "pristine_hard_invariants": invariants,
        "raw_layer_checks": raw_checks,
        "anti_leakage_diagnostics": diagnostics,
    }

    out_path = rp["synthetic_logs_dir"] / cfg["files"]["logs"]["validation"]
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if not report["overall_passed"]:
        raise RuntimeError(f"Phase 1 validation failed! See {out_path}")

    return report


def _check_processed_hard_invariants(
    customers: pd.DataFrame,
    meta: pd.DataFrame,
    tx: pd.DataFrame,
    app: pd.DataFrame,
    tkt: pd.DataFrame,
    view: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run comprehensive Phase 2 hard-invariant validation across all 5 processed tables + customer view."""
    checks: dict[str, dict[str, Any]] = {}
    as_of_ts = pd.Timestamp(cfg["temporal"]["as_of_timestamp"])
    obs_start = pd.Timestamp(cfg["temporal"]["observation_start"])
    obs_end = pd.Timestamp(cfg["temporal"]["observation_end"])
    obs_year = int(cfg["temporal"]["observation_start"][:4])
    t0_max = pd.Timestamp(cfg["temporal"]["tenure_zero_open_max"])
    fb = cfg["enums"]["cleaning_fallbacks"]

    cust_ids = set(customers["customer_id"].to_numpy())
    meta_dates = pd.to_datetime(meta["account_open_date"])

    # 1. PK & 1-to-1 checks
    checks["pk_customers_unique"] = {"violations": int(customers["customer_id"].duplicated().sum())}
    checks["pk_customer_metadata_unique_1to1"] = {
        "violations": int(meta["customer_id"].duplicated().sum() + len(set(meta["customer_id"]) ^ cust_ids))
    }
    checks["pk_transactions_unique"] = {"violations": int(tx["transaction_id"].duplicated().sum())}
    checks["pk_monthly_app_usage_unique"] = {
        "violations": int(app.duplicated(subset=["customer_id", "month"]).sum())
    }
    checks["pk_support_tickets_unique"] = {"violations": int(tkt["ticket_id"].duplicated().sum())}

    # 2. FK integrity
    checks["fk_transactions_customer_id"] = {"violations": int((~tx["customer_id"].isin(cust_ids)).sum())}
    checks["fk_app_usage_customer_id"] = {"violations": int((~app["customer_id"].isin(cust_ids)).sum())}
    checks["fk_tickets_customer_id"] = {"violations": int((~tkt["customer_id"].isin(cust_ids)).sum())}

    # 3. Allowed values (canonical + documented processed cleaning fallbacks ONLY)
    allowed_os = set(cfg["enums"]["device_os"]) | {fb["device_os"]}
    allowed_ch = set(cfg["enums"]["transaction_channels"]) | {fb["transaction_channel"]}
    allowed_cat = set(cfg["enums"]["issue_categories"]) | {fb["issue_category"]}

    checks["enum_device_os_with_fallback"] = {
        "violations": int(meta["device_os"].isna().sum() + (~meta["device_os"].isin(allowed_os)).sum())
    }
    checks["enum_transaction_type"] = {
        "violations": int(tx["transaction_type"].isna().sum() + (~tx["transaction_type"].isin(cfg["enums"]["transaction_types"])).sum())
    }
    checks["enum_transaction_channel_with_fallback"] = {
        "violations": int(tx["transaction_channel"].isna().sum() + (~tx["transaction_channel"].isin(allowed_ch)).sum())
    }
    checks["enum_issue_category_with_fallback"] = {
        "violations": int(tkt["issue_category"].isna().sum() + (~tkt["issue_category"].isin(allowed_cat)).sum())
    }
    checks["enum_resolution_status"] = {
        "violations": int(tkt["resolution_status"].isna().sum() + (~tkt["resolution_status"].isin(cfg["enums"]["resolution_statuses"])).sum())
    }
    checks["transactions_is_suspected_duplicate_bool"] = {
        "violations": int(
            (tx["is_suspected_duplicate"].dtype != np.bool_) + int(tx["is_suspected_duplicate"].isna().sum())
        )
    }

    # 4. Exact calendar-year account_open_date & temporal bounds
    cm = customers[["customer_id", "tenure"]].merge(meta[["customer_id", "account_open_date"]], on="customer_id")
    cm["open_dt"] = pd.to_datetime(cm["account_open_date"])
    t0 = cm["tenure"] == 0
    bad_t0 = ((cm.loc[t0, "open_dt"] < obs_start) | (cm.loc[t0, "open_dt"] > t0_max)).sum()
    tpos = cm.loc[~t0]
    bad_tpos = (tpos["open_dt"].dt.year != (obs_year - tpos["tenure"])).sum()
    checks["account_open_date_matches_tenure"] = {"violations": int(bad_t0 + bad_tpos)}

    open_map = pd.Series(meta_dates.to_numpy(), index=meta["customer_id"].to_numpy())
    tx_lower = tx["customer_id"].map(open_map).clip(lower=obs_start)
    checks["temporal_transactions_bounds"] = {
        "violations": int(((tx["transaction_timestamp"] > as_of_ts) | (tx["transaction_timestamp"] < tx_lower)).sum())
    }
    tkt_dt = pd.to_datetime(tkt["ticket_date"])
    tkt_lower = tkt["customer_id"].map(open_map).clip(lower=obs_start)
    checks["temporal_tickets_bounds"] = {
        "violations": int(((tkt_dt > obs_end) | (tkt_dt < tkt_lower)).sum())
    }

    # 5. Eligible-month panel completeness & Web Only + ATM deterministic rules
    expected_panel_rows = int(np.where(meta_dates.dt.year == obs_year, 13 - meta_dates.dt.month, 12).sum())
    checks["eligible_month_panel_completeness"] = {
        "violations": int(abs(len(app) - expected_panel_rows)),
        "expected_rows": expected_panel_rows,
        "actual_rows": int(len(app)),
    }

    web_only_cids = set(meta.loc[meta["device_os"] == "Web Only", "customer_id"].to_numpy())
    bad_web_tx = ((tx["customer_id"].isin(web_only_cids)) & (tx["transaction_channel"] == "Mobile App")).sum()
    web_app = app.loc[app["customer_id"].isin(web_only_cids)]
    bad_web_app = (
        (web_app["app_login_count"] != 0)
        | (web_app["failed_login_count"] != 0)
        | (web_app["avg_session_duration_sec"].notna())
    ).sum()
    checks["web_only_business_rules"] = {"violations": int(bad_web_tx + bad_web_app)}

    bad_atm = ((tx["transaction_type"] == "atm_withdrawal") & (tx["transaction_channel"] != "ATM")).sum()
    checks["atm_withdrawal_strictly_atm_channel"] = {"violations": int(bad_atm)}

    # 6. Sign rules & 0-orphan refund referential/temporal/cap integrity
    is_ref = tx["transaction_type"] == "refund"
    bad_non_ref_amt = (tx.loc[~is_ref, "transaction_amount"] <= 0.0).sum()
    bad_ref_amt = (tx.loc[is_ref, "transaction_amount"] >= 0.0).sum()
    bad_non_ref_rel = tx.loc[~is_ref, "related_transaction_id"].notna().sum()
    bad_ref_rel_null = tx.loc[is_ref, "related_transaction_id"].isna().sum()
    checks["transaction_amount_sign_and_null_rules"] = {
        "violations": int(bad_non_ref_amt + bad_ref_amt + bad_non_ref_rel + bad_ref_rel_null)
    }

    parents = tx.loc[
        tx["transaction_type"] == "purchase",
        ["transaction_id", "customer_id", "transaction_timestamp", "transaction_amount"],
    ].rename(
        columns={
            "transaction_id": "related_transaction_id",
            "customer_id": "parent_customer_id",
            "transaction_timestamp": "parent_ts",
            "transaction_amount": "parent_amount",
        }
    )
    refs = tx.loc[is_ref].merge(parents, on="related_transaction_id", how="left")
    orphan_ref = refs["parent_customer_id"].isna().sum()
    wrong_cust_ref = (refs["customer_id"] != refs["parent_customer_id"]).sum()
    bad_ref_ts = (refs["transaction_timestamp"] <= refs["parent_ts"]).sum()
    cum_ref = refs.groupby("related_transaction_id", as_index=False).agg(
        total_ref_abs=("transaction_amount", lambda s: float(np.abs(s).sum())),
        parent_amount=("parent_amount", "first"),
    )
    exceed_cap = (cum_ref["total_ref_abs"] > cum_ref["parent_amount"] + 1e-6).sum()
    checks["refund_zero_orphan_temporal_and_cap_integrity"] = {
        "violations": int(orphan_ref + wrong_cust_ref + bad_ref_ts + exceed_cap),
        "refund_count": int(len(refs)),
    }

    # 7. Integer non-negative counts & structural nulls
    bad_dtypes = int(app["app_login_count"].dtype != np.int64) + int(app["failed_login_count"].dtype != np.int64)
    bad_counts = (
        (app["app_login_count"] < 0)
        | (app["failed_login_count"] < 0)
        | app["app_login_count"].isna()
        | app["failed_login_count"].isna()
    ).sum()
    bad_app_nulls = (
        ((app["app_login_count"] == 0) & app["avg_session_duration_sec"].notna())
        | ((app["app_login_count"] > 0) & app["avg_session_duration_sec"].isna())
    ).sum()
    bad_tkt_nulls = (
        ((tkt["resolution_status"] == "Open") & tkt["resolution_hours"].notna())
        | ((tkt["resolution_status"] != "Open") & tkt["resolution_hours"].isna())
        | (tkt["resolution_hours"].fillna(1.0) <= 0.0)
    ).sum()
    checks["counts_int64_and_structural_nulls"] = {
        "violations": int(bad_dtypes + bad_counts + bad_app_nulls + bad_tkt_nulls)
    }

    # 8. Customer-level clean view (bank_churn_clean) contract checks
    non_snake = [c for c in view.columns if c != c.lower() or " " in c]
    non_struct_cols = [c for c in view.columns if c not in ("avg_session_duration_sec_mean", "avg_resolution_hours")]
    view_nulls = int(view[non_struct_cols].isna().sum().sum())
    bad_net_spend = int(
        (np.abs((view["gross_purchase_amount"] + view["total_refund_amount"]) - view["net_spending"]) > 0.02).sum()
    )
    bad_signs_view = int(
        (view["gross_purchase_amount"] < 0).sum()
        + (view["total_refund_amount"] > 0).sum()
        + (view["net_spending"] < -0.01).sum()
        + (view["total_deposit_inflow"] < 0).sum()
    )
    checks["bank_churn_clean_view_contract"] = {
        "violations": int(
            abs(len(view) - len(customers))
            + view["customer_id"].duplicated().sum()
            + len(set(view["customer_id"]) ^ cust_ids)
            + len(non_snake)
            + view_nulls
            + bad_net_spend
            + bad_signs_view
        ),
        "rows": int(len(view)),
        "columns": int(view.shape[1]),
    }

    total_violations = sum(v["violations"] for v in checks.values())
    return {
        "passed": total_violations == 0,
        "total_violations": int(total_violations),
        "checks": checks,
    }


def run_phase2_validation(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run comprehensive Phase 2 validation on all processed outputs + anti-leakage diagnostics."""
    cfg = cfg or load_config()
    rp = cfg["resolved_paths"]
    proc_dir = rp["processed_dir"]

    customers = pd.read_parquet(proc_dir / "customers.parquet")
    meta = pd.read_parquet(proc_dir / "customer_metadata.parquet")
    tx = pd.read_parquet(proc_dir / "transactions.parquet")
    app = pd.read_parquet(proc_dir / "monthly_app_usage.parquet")
    tkt = pd.read_parquet(proc_dir / "support_tickets.parquet")
    view = pd.read_parquet(proc_dir / "bank_churn_clean.parquet")

    invariants = _check_processed_hard_invariants(customers, meta, tx, app, tkt, view, cfg)

    # Anti-leakage diagnostic check on processed tables (using clean default: is_suspected_duplicate == False)
    tx_non_dup = tx.loc[~tx["is_suspected_duplicate"]]
    diag_df = _build_diagnostic_features(customers, meta, tx_non_dup, app, tkt, cfg)
    diagnostics = _run_anti_leakage_diagnostics(diag_df, cfg)

    report = {
        "schema_version": "v1.0-clean",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "phase": 2,
        "overall_passed": bool(invariants["passed"]),
        "kaggle_raw_sha256_verified": sha256_file(rp["kaggle_raw_csv"]),
        "processed_hard_invariants": invariants,
        "anti_leakage_diagnostics_processed": diagnostics,
    }

    out_path = rp["synthetic_logs_dir"] / cfg["files"]["logs"]["validation"]
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if not report["overall_passed"]:
        raise RuntimeError(f"Phase 2 validation failed! See {out_path}")

    return report


if __name__ == "__main__":
    res = run_phase1_validation()
    print(json.dumps({"overall_passed": res["overall_passed"], "total_violations": res["pristine_hard_invariants"]["total_violations"]}, indent=2))
