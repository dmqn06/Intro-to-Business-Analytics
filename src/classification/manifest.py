"""Build or merge-safely update models/model_manifest.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.classification.config import (
    ALL_INPUT_FEATURES,
    BASE_KAGGLE_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_LABELS,
    INTEGER_FEATURES,
    MANIFEST_PATH,
    MANIFEST_TEMPLATE_PATH,
    STRUCTURAL_NULL_FEATURES,
    TARGET_COL,
)

# Domain-aligned min/max bounds grounded in docs/data_dictionary.md with safe headroom
# so legitimate boundary inputs (e.g., recency_days=0.0) are never rejected with HTTP 422.
CONTRACT_NUMERIC_BOUNDS: dict[str, tuple[int | float, int | float]] = {
    "credit_score": (350, 850),
    "age": (18, 100),
    "tenure": (0, 10),
    "balance": (0.0, 300000.0),
    "products_number": (1, 4),
    "estimated_salary": (0.0, 300000.0),
    "eligible_months_2025": (1, 12),
    "recency_days": (0.0, 365.0),
    "tx_count_12m": (0, 500),
    "tx_count_q4": (0, 200),
    "tx_count_q1q3": (0, 400),
    "tx_monthly_avg": (0.0, 100.0),
    "gross_purchase_amount": (0.0, 50000.0),
    "total_refund_amount": (-50000.0, 0.0),
    "net_spending": (0.0, 50000.0),
    "refund_count_12m": (0, 50),
    "total_deposit_inflow": (0.0, 100000.0),
    "mobile_app_tx_share": (0.0, 1.0),
    "internet_banking_tx_share": (0.0, 1.0),
    "atm_tx_share": (0.0, 1.0),
    "branch_tx_share": (0.0, 1.0),
    "app_logins_12m": (0, 2400),
    "app_logins_q4": (0, 600),
    "app_logins_monthly_avg": (0.0, 200.0),
    "failed_logins_12m": (0, 360),
    "avg_session_duration_sec_mean": (15.0, 3600.0),
    "ticket_count_12m": (0, 50),
    "open_or_escalated_tickets_12m": (0, 50),
    "avg_resolution_hours": (0.5, 720.0),
}


def _python_scalar(val: Any, is_int: bool) -> int | float:
    if is_int:
        return int(round(float(val)))
    return round(float(val), 2)


def _has_real_segments(segments: dict[str, Any]) -> bool:
    if not segments:
        return False
    return all(
        isinstance(meta, dict)
        and bool(meta.get("persona_name"))
        and not str(meta.get("persona_name", "")).startswith("Replace With")
        for meta in segments.values()
    )


def _build_consistent_defaults(df_full: pd.DataFrame) -> dict[str, Any]:
    """Build internally consistent default customer profile matching domain invariants."""
    defaults: dict[str, Any] = {}
    for col in ALL_INPUT_FEATURES:
        series = df_full[col]
        if col in CATEGORICAL_FEATURES:
            defaults[col] = str(series.mode(dropna=True).iloc[0])
        elif col in {"credit_card", "active_member"}:
            defaults[col] = int(series.mode(dropna=True).iloc[0])
        else:
            is_int = col in INTEGER_FEATURES
            defaults[col] = _python_scalar(series.median(), is_int)

    # Enforce cross-field banking & data-contract invariants on default profile
    defaults["country"] = "France"
    defaults["branch_region"] = "Ile-de-France"
    defaults["device_os"] = "Android"
    defaults["tenure"] = 5
    defaults["eligible_months_2025"] = 12

    defaults["tx_count_q4"] = 10
    defaults["tx_count_q1q3"] = 30
    defaults["tx_count_12m"] = 40
    defaults["tx_monthly_avg"] = round(40 / 12, 2)

    gross_purchase = round(float(df_full["gross_purchase_amount"].median()), 2)
    defaults["gross_purchase_amount"] = gross_purchase
    defaults["refund_count_12m"] = 0
    defaults["total_refund_amount"] = 0.0
    defaults["net_spending"] = round(gross_purchase + 0.0, 2)

    defaults["mobile_app_tx_share"] = 0.52
    defaults["internet_banking_tx_share"] = 0.26
    defaults["atm_tx_share"] = 0.13
    defaults["branch_tx_share"] = 0.09

    defaults["app_logins_12m"] = 64
    defaults["app_logins_q4"] = 15
    defaults["app_logins_monthly_avg"] = round(64 / 12, 2)
    defaults["failed_logins_12m"] = 2
    defaults["avg_session_duration_sec_mean"] = round(
        float(df_full["avg_session_duration_sec_mean"].dropna().median()), 1
    )

    defaults["ticket_count_12m"] = 0
    defaults["open_or_escalated_tickets_12m"] = 0
    defaults["avg_resolution_hours"] = None
    return defaults


def build_model_manifest(
    df_full: pd.DataFrame,
    test_metrics: dict[str, Any],
    decision_threshold: float,
    used_by_churn_features: list[str] | None = None,
    template_path: Path = MANIFEST_TEMPLATE_PATH,
    output_path: Path = MANIFEST_PATH,
) -> dict[str, Any]:
    """Generate or merge-safely update models/model_manifest.json.

    Reads from ``output_path`` when it already exists so Segmentation outputs
    (``segments`` and any ``"segmentation"`` entries in ``used_by``) are never
    overwritten when Classification runs or merges afterward.
    """
    source_path = output_path if output_path.exists() else template_path
    with source_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Preserve ALL existing segmentation used_by memberships (base + synthetic)
    existing_seg_features = {
        feat["name"]
        for feat in manifest.get("features", [])
        if "segmentation" in feat.get("used_by", [])
    }

    churn_input_set = set(used_by_churn_features or ALL_INPUT_FEATURES)
    consistent_defaults = _build_consistent_defaults(df_full)
    features_spec: list[dict[str, Any]] = []

    for col in ALL_INPUT_FEATURES:
        role = "base" if col in BASE_KAGGLE_FEATURES else "synthetic"
        required = col not in STRUCTURAL_NULL_FEATURES
        used_by: list[str] = []
        if col in churn_input_set:
            used_by.append("churn")
        if col in existing_seg_features:
            used_by.append("segmentation")

        entry: dict[str, Any] = {
            "name": col,
            "label": FEATURE_LABELS.get(col, col.replace("_", " ").title()),
            "role": role,
            "required": required,
        }

        series = df_full[col]
        if col in CATEGORICAL_FEATURES:
            choices = sorted(str(v) for v in series.dropna().unique())
            entry["dtype"] = "category"
            entry["choices"] = choices
            entry["default"] = consistent_defaults[col]
        elif col in {"credit_card", "active_member"}:
            entry["dtype"] = "int"
            entry["choices"] = [0, 1]
            entry["default"] = consistent_defaults[col]
        else:
            is_int = col in INTEGER_FEATURES
            obs_min = float(series.dropna().min())
            obs_max = float(series.dropna().max())
            cfg_min, cfg_max = CONTRACT_NUMERIC_BOUNDS[col]
            bound_min = min(float(cfg_min), obs_min)
            bound_max = max(float(cfg_max), obs_max)
            entry["dtype"] = "int" if is_int else "float"
            entry["min"] = _python_scalar(bound_min, is_int)
            entry["max"] = _python_scalar(bound_max, is_int)
            entry["default"] = consistent_defaults[col]

        entry["used_by"] = used_by
        features_spec.append(entry)

    # Preserve segmentation-only derived features (not present in bank_churn_clean.parquet)
    known_names = set(ALL_INPUT_FEATURES)
    for feat in manifest.get("features", []):
        fname = feat.get("name", "")
        if (
            fname
            and fname not in known_names
            and "replace_me" not in fname
            and "segmentation" in feat.get("used_by", [])
        ):
            features_spec.append(feat)

    # Round threshold and define strictly ascending risk tiers
    th = round(float(decision_threshold), 2)
    low_max = th if 0.0 < th < 0.65 else 0.35

    existing_segments = manifest.get("segments", {})
    manifest["stage"] = "ready_for_mlops" if _has_real_segments(existing_segments) else "classification_ready"
    manifest["python_version"] = "3.12"
    manifest["integration_mode"] = manifest.get("integration_mode", "independent")
    manifest["features"] = features_spec
    manifest["churn_config"] = {
        "target_column": TARGET_COL,
        "decision_threshold": th,
        "risk_tiers": [
            {"name": "Low", "max_prob": low_max},
            {"name": "Medium", "max_prob": 0.65},
            {"name": "High", "max_prob": 1.0},
        ],
        "baseline_metrics": {
            "roc_auc": round(float(test_metrics["roc_auc"]), 4),
            "precision": round(float(test_metrics["precision"]), 4),
            "recall": round(float(test_metrics["recall"]), 4),
            "f1": round(float(test_metrics["f1"]), 4),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest
