"""Evidently 0.7.x Data Drift & Performance Monitoring Engine with Retraining Triggers.

Compares an incoming production batch against the strictly held-out reference dataset
(`models/reference_data.parquet`, 2,000 rows x 35 canonical features + `churn`) using
Evidently `DataDriftPreset` and (when ground-truth `churn` labels are present)
`ClassificationPreset` + thresholded scikit-learn metrics, evaluating manifest triggers:
  - `min_samples`               (default 30)
  - `data_drift_share_warning`  (default 0.25)
  - `data_drift_share_retrain`  (default 0.40)
  - `roc_auc_drop_retrain`      (default 0.05 vs baseline)
  - `f1_drop_retrain`           (default 0.07 vs baseline)
"""

from __future__ import annotations

from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
from typing import Any
import uuid

from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.presets import ClassificationPreset, DataDriftPreset
import joblib
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from mlops.monitoring.storage import get_reports_dir, save_monitoring_run


REPO_ROOT = Path(__file__).resolve().parents[2]
MIN_PERF_TRIGGER_SAMPLES = 100
MIN_PERF_TRIGGER_CLASS_COUNT = 15


def get_models_dir() -> Path:
    env_dir = os.getenv("MODELS_DIR")
    return Path(env_dir) if env_dir else (REPO_ROOT / "models")


def load_monitoring_context(models_dir: Path | None = None) -> dict[str, Any]:
    mdir = models_dir or get_models_dir()
    manifest = json.loads((mdir / "model_manifest.json").read_text(encoding="utf-8"))
    ref_df = pd.read_parquet(mdir / manifest["artifacts"]["reference_data_path"])
    churn_pipe = joblib.load(mdir / manifest["artifacts"]["churn_model_path"])
    return {
        "manifest": manifest,
        "reference_df": ref_df,
        "churn_pipeline": churn_pipe,
        "models_dir": mdir,
    }


def _extract_drift_summary(
    snap_dict: dict[str, Any],
    feature_cols: list[str],
) -> tuple[int, int, float, list[dict[str, Any]]]:
    """Parse Evidently 0.7.x snapshot dict into drifted feature count, share, and per-feature details."""
    feature_set = set(feature_cols)
    drifted_features: list[dict[str, Any]] = []
    per_feature_checked = 0
    fallback_count: int | None = None
    fallback_share: float = 0.0

    for item in snap_dict.get("metrics", []):
        cfg = item.get("config", {})
        mtype = str(cfg.get("type", ""))
        val = item.get("value")

        if mtype.endswith("DriftedColumnsCount") and isinstance(val, dict):
            fallback_count = int(round(float(val.get("count", 0.0))))
            fallback_share = float(val.get("share", 0.0))

        elif mtype.endswith("ValueDrift"):
            col = str(cfg.get("column", ""))
            if col not in feature_set:
                continue
            per_feature_checked += 1
            method = str(cfg.get("method", ""))
            threshold = float(cfg.get("threshold", 0.05))
            stat_val = float(val) if val is not None else 0.0
            is_distance_method = any(
                k in method.lower()
                for k in ("wasserstein", "jensen", "psi", "distance", "hellinger", "kl_div", "manhattan")
            )
            is_drifted = (stat_val >= threshold) if is_distance_method else (stat_val < threshold)
            drifted_features.append(
                {
                    "feature": col,
                    "method": method,
                    "value": round(stat_val, 5),
                    "threshold": threshold,
                    "drifted": bool(is_drifted),
                }
            )

    if fallback_count is not None and len(feature_cols) > 0:
        drifted_count = int(fallback_count)
        total_cols = len(feature_cols)
        drift_share = float(fallback_share)
    elif per_feature_checked > 0:
        drifted_count = sum(1 for f in drifted_features if f["drifted"])
        total_cols = per_feature_checked
        drift_share = drifted_count / total_cols
    else:
        drifted_count = 0
        total_cols = len(feature_cols)
        drift_share = 0.0

    # Sort strongest statistical drift first (lowest p-value first among drifted features)
    drifted_features.sort(key=lambda x: (not x["drifted"], x["value"], x["feature"]))
    return int(drifted_count), int(total_cols), round(float(drift_share), 4), drifted_features


def evaluate_trigger_status(
    n_samples: int,
    drift_share: float,
    roc_auc: float | None,
    f1: float | None,
    manifest: dict[str, Any],
    n_positives: int | None = None,
    n_negatives: int | None = None,
) -> tuple[str, list[str]]:
    """Evaluate concrete retraining trigger rules defined in models/model_manifest.json."""
    th = manifest["monitoring_thresholds"]
    base = manifest["churn_config"]["baseline_metrics"]
    reasons: list[str] = []

    if n_samples < int(th["min_samples"]):
        return "INSUFFICIENT_DATA", [
            f"Sample count ({n_samples}) below minimum threshold ({th['min_samples']})."
        ]

    retrain = False
    warning = False

    if drift_share >= float(th["data_drift_share_retrain"]):
        retrain = True
        reasons.append(
            f"Severe data drift: {drift_share * 100:.1f}% of features drifted "
            f"(>= {float(th['data_drift_share_retrain']) * 100:.0f}% retrain threshold)."
        )
    elif drift_share >= float(th["data_drift_share_warning"]):
        warning = True
        reasons.append(
            f"Moderate data drift warning: {drift_share * 100:.1f}% of features drifted "
            f"(>= {float(th['data_drift_share_warning']) * 100:.0f}% warning threshold)."
        )

    perf_sample_sufficient = (
        n_samples >= MIN_PERF_TRIGGER_SAMPLES
        and (n_positives is None or n_positives >= MIN_PERF_TRIGGER_CLASS_COUNT)
        and (n_negatives is None or n_negatives >= MIN_PERF_TRIGGER_CLASS_COUNT)
    )

    if perf_sample_sufficient:
        if roc_auc is not None and base.get("roc_auc") is not None:
            auc_drop = float(base["roc_auc"]) - float(roc_auc)
            if auc_drop >= float(th["roc_auc_drop_retrain"]):
                retrain = True
                reasons.append(
                    f"ROC-AUC degraded by {auc_drop:.4f} (current {roc_auc:.4f} vs baseline {base['roc_auc']:.4f}; "
                    f"trigger >= {th['roc_auc_drop_retrain']})."
                )

        if f1 is not None and base.get("f1") is not None:
            f1_drop = float(base["f1"]) - float(f1)
            if f1_drop >= float(th["f1_drop_retrain"]):
                retrain = True
                reasons.append(
                    f"F1 degraded by {f1_drop:.4f} (current {f1:.4f} vs baseline {base['f1']:.4f}; "
                    f"trigger >= {th['f1_drop_retrain']})."
                )

    if retrain:
        return "RETRAIN_REQUIRED", reasons
    if warning:
        return "WARNING", reasons
    if (roc_auc is not None or f1 is not None) and not perf_sample_sufficient:
        return "OK", [
            "All feature distributions remain within healthy baseline bounds "
            f"(performance triggers require >= {MIN_PERF_TRIGGER_SAMPLES} labeled rows and "
            f">= {MIN_PERF_TRIGGER_CLASS_COUNT} samples per class to avoid small-sample variance)."
        ]
    return "OK", ["All feature distributions and performance metrics remain within healthy baseline bounds."]


def evaluate_monitoring_batch(
    current_df: pd.DataFrame,
    period_label: str,
    source: str = "uploaded_csv",
    run_id: str | None = None,
    created_at: str | None = None,
    context: dict[str, Any] | None = None,
    db_path: Path | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Evidently 0.7.x drift (+ performance if labels present) and persist results."""
    ctx = context or load_monitoring_context()
    manifest: dict[str, Any] = ctx["manifest"]
    ref_df: pd.DataFrame = ctx["reference_df"].copy()
    churn_pipe = ctx["churn_pipeline"]

    target_col = str(manifest["churn_config"]["target_column"])
    threshold = float(manifest["churn_config"]["decision_threshold"])

    # Monitor strictly the canonical 35 churn input features present in reference_data.parquet
    feature_specs = [
        f for f in manifest["features"]
        if "churn" in f.get("used_by", []) and f["name"] in ref_df.columns
    ]
    feature_cols = [f["name"] for f in feature_specs]
    cat_cols = [f["name"] for f in feature_specs if f["dtype"] == "category"]
    num_cols = [f["name"] for f in feature_specs if f["dtype"] != "category"]

    # Guard against unrelated / malformed CSVs missing the majority of model features
    present_features = [c for c in feature_cols if c in current_df.columns]
    min_required_cols = max(10, len(feature_cols) // 2)
    if len(present_features) < min_required_cols:
        raise ValueError(
            f"Uploaded dataset only matches {len(present_features)}/{len(feature_cols)} expected feature columns "
            f"(need at least {min_required_cols} canonical bank_churn_clean columns)."
        )

    cur_df = current_df.copy()
    for f in feature_specs:
        col = f["name"]
        if col not in cur_df.columns:
            cur_df[col] = f.get("default")
        if f["dtype"] in ("int", "float"):
            cur_df[col] = pd.to_numeric(cur_df[col], errors="coerce")
            if f.get("required", True) and cur_df[col].isna().any():
                cur_df[col] = cur_df[col].fillna(float(f.get("default", 0.0)))
        else:
            default_cat = str(f.get("default", "Unknown"))
            cur_df[col] = cur_df[col].where(cur_df[col].notna(), default_cat).astype(str)

    for col in cat_cols:
        ref_df[col] = ref_df[col].where(ref_df[col].notna(), "Unknown").astype(str)

    # Validate optional target column strictly before scoring/Evidently so bad labels return HTTP 400 (not 500)
    has_labels = False
    y_true = None
    if target_col in cur_df.columns and cur_df[target_col].notna().any():
        if cur_df[target_col].isna().any():
            raise ValueError(f"Column '{target_col}' contains partial missing values; provide all binary 0/1 labels or omit the column.")
        parsed_target = pd.to_numeric(cur_df[target_col], errors="coerce")
        if parsed_target.isna().any():
            raise ValueError(f"Column '{target_col}' must contain binary integer labels 0 or 1 (non-numeric values found).")
        unique_vals = set(parsed_target.unique().tolist())
        if not unique_vals.issubset({0, 1, 0.0, 1.0}):
            raise ValueError(f"Column '{target_col}' must only contain binary values {{0, 1}}; found {sorted(unique_vals)}.")
        if len({int(v) for v in unique_vals}) >= 2:
            has_labels = True
            y_true = parsed_target.astype(int).to_numpy()

    ref_probs = churn_pipe.predict_proba(ref_df[feature_cols])[:, 1]
    ref_eval = ref_df[feature_cols + [target_col]].copy()
    ref_eval["churn_probability"] = ref_probs
    ref_eval["predicted_churn"] = (ref_probs >= threshold).astype(int)

    cur_probs = churn_pipe.predict_proba(cur_df[feature_cols])[:, 1]

    cur_eval = cur_df[feature_cols].copy()
    cur_eval["churn_probability"] = cur_probs
    cur_eval["predicted_churn"] = (cur_probs >= threshold).astype(int)

    roc_auc_val: float | None = None
    prec_val: float | None = None
    rec_val: float | None = None
    f1_val: float | None = None

    retrain_share = float(manifest["monitoring_thresholds"]["data_drift_share_retrain"])
    # Unified hypothesis tests (KS for numeric, Chi-square for categorical, alpha=0.01):
    # eliminates small-sample distance false alarms (n=30..60) and guarantees a single p-value scale across all 35 features.
    drift_preset = DataDriftPreset(
        columns=feature_cols,
        drift_share=retrain_share,
        num_method="ks",
        cat_method="chisquare",
        num_threshold=0.01,
        cat_threshold=0.01,
    )

    if has_labels and y_true is not None:
        y_pred = (cur_probs >= threshold).astype(int)
        cur_eval[target_col] = y_true
        roc_auc_val = round(float(roc_auc_score(y_true, cur_probs)), 4)
        prec_val = round(float(precision_score(y_true, y_pred, zero_division=0)), 4)
        rec_val = round(float(recall_score(y_true, y_pred, zero_division=0)), 4)
        f1_val = round(float(f1_score(y_true, y_pred, zero_division=0)), 4)

        data_def = DataDefinition(
            numerical_columns=num_cols + ["churn_probability"],
            categorical_columns=cat_cols,
            classification=[
                BinaryClassification(
                    target=target_col,
                    prediction_labels="predicted_churn",
                    prediction_probas="churn_probability",
                    pos_label=1,
                )
            ],
        )
        ref_ds = Dataset.from_pandas(ref_eval, data_definition=data_def)
        cur_ds = Dataset.from_pandas(cur_eval, data_definition=data_def)
        ev_report = Report([drift_preset, ClassificationPreset(probas_threshold=threshold)])
    else:
        data_def = DataDefinition(
            numerical_columns=num_cols + ["churn_probability"],
            categorical_columns=cat_cols,
        )
        ref_ds = Dataset.from_pandas(ref_eval[feature_cols + ["churn_probability"]], data_definition=data_def)
        cur_ds = Dataset.from_pandas(cur_eval[feature_cols + ["churn_probability"]], data_definition=data_def)
        ev_report = Report([drift_preset])

    snapshot = ev_report.run(cur_ds, ref_ds)
    snap_dict = snapshot.dict()

    drifted_count, total_cols, drift_share, feature_drift_details = _extract_drift_summary(snap_dict, feature_cols)
    n_pos = int((y_true == 1).sum()) if (has_labels and y_true is not None) else None
    n_neg = int((y_true == 0).sum()) if (has_labels and y_true is not None) else None
    status, trigger_reasons = evaluate_trigger_status(
        n_samples=len(cur_eval),
        drift_share=drift_share,
        roc_auc=roc_auc_val,
        f1=f1_val,
        manifest=manifest,
        n_positives=n_pos,
        n_negatives=n_neg,
    )

    rid = run_id or f"run_{uuid.uuid4().hex[:10]}"
    ts = created_at or datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
    rdir = reports_dir or get_reports_dir()
    rdir.mkdir(parents=True, exist_ok=True)
    html_path = rdir / f"{rid}.html"
    snapshot.save_html(str(html_path))

    top_drifted = [f for f in feature_drift_details if f["drifted"]][:12]
    run_record = {
        "run_id": rid,
        "period_label": period_label,
        "created_at": ts,
        "source": source,
        "n_samples": int(len(cur_eval)),
        "drifted_columns_count": drifted_count,
        "total_columns": total_cols,
        "drift_share": drift_share,
        "roc_auc": roc_auc_val,
        "precision": prec_val,
        "recall": rec_val,
        "f1": f1_val,
        "status": status,
        "trigger_reasons": trigger_reasons,
        "report_html_path": str(html_path),
        "details": {
            "has_ground_truth_labels": bool(has_labels),
            "mean_predicted_churn_prob": round(float(cur_probs.mean()), 4),
            "predicted_churn_rate": round(float((cur_probs >= threshold).mean()), 4),
            "top_drifted_features": top_drifted,
        },
    }
    save_monitoring_run(run_record, db_path=db_path)
    # Reclaim large Evidently snapshot/HTML buffers promptly for 512 MB free-tier containers (e.g., Render)
    del snapshot, snap_dict, ev_report, ref_ds, cur_ds, ref_eval, cur_eval, cur_df, ref_df
    gc.collect()
    return run_record
