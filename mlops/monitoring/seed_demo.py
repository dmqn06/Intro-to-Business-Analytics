"""Cold-Start Monitoring Pre-Seeder (Option A — 3 Progressive Demo Periods).

Pre-generates 3 progressive monitoring runs tagged `source="demo_seed"` along with
their interactive Evidently 0.7.x HTML reports against the real held-out reference
dataset (`models/reference_data.parquet`, 35 canonical features) so the Monitoring
Dashboard opens populated immediately after a Hugging Face Space cold restart:
  1. `2026-01 (Month 1 — Baseline)`       -> OK
  2. `2026-02 (Month 2 — Moderate Drift)` -> WARNING
  3. `2026-03 (Month 3 — Severe Shift)`   -> RETRAIN_REQUIRED

Also writes `mlops/monitoring/sample_monitoring_batch.csv` (a ready-to-upload CSV
batch matching the exact 35 canonical features + `churn` target).

Usage:
    python -m mlops.monitoring.seed_demo
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops.monitoring.engine import evaluate_monitoring_batch, load_monitoring_context
from mlops.monitoring.storage import init_db, list_monitoring_runs


REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_month1_ok(ref_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Month 1: Healthy production traffic sampled from held-out reference distribution."""
    batch = ref_df.sample(n=min(600, len(ref_df)), replace=False, random_state=101).copy().reset_index(drop=True)
    batch["balance"] = (batch["balance"] * rng.normal(1.0, 0.01, len(batch))).clip(lower=0.0).round(2)
    return batch


def _make_month2_warning(ref_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Month 2: Moderate drift across ~11 behavioral/RFM columns (~31% drift share -> WARNING)."""
    batch = ref_df.sample(n=min(600, len(ref_df)), replace=False, random_state=202).copy().reset_index(drop=True)
    elig = batch["eligible_months_2025"].clip(lower=1)

    batch["tx_count_q1q3"] = np.maximum(0, np.rint(batch["tx_count_q1q3"] * 0.76 - 2)).astype(int)
    batch["tx_count_q4"] = np.maximum(0, np.rint(batch["tx_count_q4"] * 0.58 - 1)).astype(int)
    batch["tx_count_12m"] = (batch["tx_count_q1q3"] + batch["tx_count_q4"]).astype(int)
    batch["tx_monthly_avg"] = (batch["tx_count_12m"] / elig).round(2)
    batch["recency_days"] = (batch["recency_days"] + rng.uniform(12.0, 26.0, len(batch))).clip(upper=365.0).round(2)
    batch["gross_purchase_amount"] = (batch["gross_purchase_amount"] * 0.68).round(2)
    batch["net_spending"] = np.maximum(0.0, batch["gross_purchase_amount"] + batch["total_refund_amount"]).round(2)
    batch["app_logins_12m"] = np.maximum(0, np.rint(batch["app_logins_12m"] * 0.70 - 4)).astype(int)
    batch["app_logins_q4"] = np.minimum(
        batch["app_logins_12m"],
        np.maximum(0, np.rint(batch["app_logins_q4"] * 0.52 - 1)),
    ).astype(int)
    batch["app_logins_monthly_avg"] = (batch["app_logins_12m"] / elig).clip(0.0, 200.0).round(2)
    batch["mobile_app_tx_share"] = (batch["mobile_app_tx_share"] * 0.78).clip(0.0, 1.0).round(4)
    return batch


def _make_month3_retrain(ref_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Month 3: Severe multi-axis covariate + concept shift (>= 40% drift & AUC/F1 drop -> RETRAIN_REQUIRED)."""
    batch = ref_df.sample(n=min(600, len(ref_df)), replace=False, random_state=303).copy().reset_index(drop=True)
    elig = batch["eligible_months_2025"].clip(lower=1)

    batch["age"] = np.clip(batch["age"] + rng.integers(8, 16, len(batch)), 18, 92)
    batch["credit_score"] = np.clip(batch["credit_score"] - rng.integers(45, 95, len(batch)), 350, 850)
    batch["balance"] = (batch["balance"] * 1.45 + 25000.0).round(2)
    batch["estimated_salary"] = (batch["estimated_salary"] * 0.72).round(2)
    batch["tenure"] = np.clip(batch["tenure"] - 2, 0, 10)
    batch["active_member"] = rng.choice([0, 1], size=len(batch), p=[0.75, 0.25])

    batch["tx_count_q1q3"] = np.maximum(0, np.rint(batch["tx_count_q1q3"] * 0.50)).astype(int)
    batch["tx_count_q4"] = np.maximum(0, np.rint(batch["tx_count_q4"] * 0.30)).astype(int)
    batch["tx_count_12m"] = (batch["tx_count_q1q3"] + batch["tx_count_q4"]).astype(int)
    batch["tx_monthly_avg"] = (batch["tx_count_12m"] / elig).round(2)
    batch["recency_days"] = (batch["recency_days"] + rng.uniform(35.0, 75.0, len(batch))).clip(upper=365.0).round(2)

    batch["gross_purchase_amount"] = (batch["gross_purchase_amount"] * 0.45).round(2)
    batch["net_spending"] = np.maximum(0.0, batch["gross_purchase_amount"] + batch["total_refund_amount"]).round(2)
    batch["total_deposit_inflow"] = (batch["total_deposit_inflow"] * 0.50).round(2)

    batch["mobile_app_tx_share"] = (batch["mobile_app_tx_share"] * 0.45).clip(0.0, 1.0).round(4)
    batch["branch_tx_share"] = (batch["branch_tx_share"] + 0.25).clip(0.0, 1.0).round(4)

    batch["app_logins_12m"] = np.maximum(0, np.rint(batch["app_logins_12m"] * 0.40)).astype(int)
    batch["app_logins_q4"] = np.minimum(
        batch["app_logins_12m"],
        np.maximum(0, np.rint(batch["app_logins_q4"] * 0.25)),
    ).astype(int)
    batch["app_logins_monthly_avg"] = (batch["app_logins_12m"] / elig).clip(0.0, 200.0).round(2)
    batch["failed_logins_12m"] = (batch["failed_logins_12m"] + rng.integers(3, 8, len(batch))).astype(int)

    batch["ticket_count_12m"] = (batch["ticket_count_12m"] + rng.integers(1, 4, len(batch))).astype(int)
    batch["open_or_escalated_tickets_12m"] = np.minimum(
        batch["ticket_count_12m"],
        batch["open_or_escalated_tickets_12m"] + rng.choice([0, 1, 2], len(batch), p=[0.35, 0.45, 0.20]),
    ).astype(int)

    # Concept shift: competitor fee-free launch causes unexpected churn shifts
    flip_mask = rng.random(len(batch)) < 0.16
    batch.loc[flip_mask, "churn"] = 1 - batch.loc[flip_mask, "churn"]
    return batch


def ensure_demo_seed_runs(
    force: bool = False,
    context: dict[str, Any] | None = None,
    db_path: Path | None = None,
    reports_dir: Path | None = None,
    write_sample_csv: bool = False,
) -> list[dict[str, Any]]:
    """Seed the 3 cold-start demo monitoring runs if not already present."""
    init_db(db_path)
    existing = list_monitoring_runs(source="demo_seed", db_path=db_path)
    if len(existing) >= 3 and not force:
        return existing

    ctx = context or load_monitoring_context()
    ref_df = ctx["reference_df"]
    rng = np.random.default_rng(42)

    batches = [
        ("demo_2026_01", "2026-01 (Month 1 — Baseline)", "2026-01-31T23:59:00Z", _make_month1_ok(ref_df, rng)),
        ("demo_2026_02", "2026-02 (Month 2 — Moderate Drift)", "2026-02-28T23:59:00Z", _make_month2_warning(ref_df, rng)),
        ("demo_2026_03", "2026-03 (Month 3 — Severe Shift)", "2026-03-31T23:59:00Z", _make_month3_retrain(ref_df, rng)),
    ]

    seeded: list[dict[str, Any]] = []
    for run_id, label, created_at, batch_df in batches:
        rec = evaluate_monitoring_batch(
            current_df=batch_df,
            period_label=label,
            source="demo_seed",
            run_id=run_id,
            created_at=created_at,
            context=ctx,
            db_path=db_path,
            reports_dir=reports_dir,
        )
        seeded.append(rec)

    if write_sample_csv:
        sample_batch_path = REPO_ROOT / "mlops" / "monitoring" / "sample_monitoring_batch.csv"
        batches[1][3].head(250).to_csv(sample_batch_path, index=False)
    return seeded


if __name__ == "__main__":
    print("[Module 7 — Monitoring Seed] Pre-seeding 3 progressive Evidently monitoring periods...")
    runs = ensure_demo_seed_runs(force=True, write_sample_csv=True)
    for r in runs:
        print(
            f"  -> {r['period_label']:34s} | status={r['status']:16s} | "
            f"drift={r['drift_share'] * 100:5.1f}% ({r['drifted_columns_count']}/{r['total_columns']}) | "
            f"ROC-AUC={r['roc_auc']} | F1={r['f1']}"
        )
    print("\nSaved sample CSV for interactive upload testing: mlops/monitoring/sample_monitoring_batch.csv")
