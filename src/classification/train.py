"""End-to-end CLI entrypoint for Module 4 (Feature Engineering) & Module 5A (Churn Prediction).

Usage (from Intro-to-Business-Analytics-main/):
    python -m src.classification.train
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from typing import Any

# Avoid Windows loky physical-core lookup warnings (wmic missing) and benign LGBM array-name notices
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore", category=UserWarning, module="joblib")
warnings.filterwarnings("ignore", message="X does not have valid feature names")

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split

from src.classification.config import (
    ALL_INPUT_FEATURES,
    CHURN_PIPELINE_PATH,
    CLEAN_DATA_PATH,
    CV_FOLDS,
    EXPERIMENT_RESULTS_PATH,
    MANIFEST_PATH,
    MODELS_DIR,
    NOTEBOOKS_DIR,
    RANDOM_STATE,
    REFERENCE_DATA_PATH,
    STRUCTURAL_NULL_FEATURES,
    TARGET_COL,
    TEST_SIZE,
)
from src.classification.evaluate import (
    compute_classification_metrics,
    compute_decile_lift_table,
    compute_subgroup_metrics,
    compute_threshold_sensitivity,
    optimize_decision_threshold,
)
from src.classification.feature_selection import (
    REDUNDANT_OR_LOW_SIGNAL_FEATURES,
    compute_feature_rankings,
    find_high_collinearity_pairs,
    get_feature_sets,
    run_feature_set_ablation,
)
from src.classification.features import ChurnFeatureEngineer
from src.classification.manifest import build_model_manifest
from src.classification.pipeline import build_full_pipeline


def _load_and_validate_dataset() -> pd.DataFrame:
    df = pd.read_parquet(CLEAN_DATA_PATH)
    expected_cols = set(ALL_INPUT_FEATURES + [TARGET_COL, "customer_id"])
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {CLEAN_DATA_PATH}: {sorted(missing)}")

    # Confirm only documented structural-null columns carry missing values
    null_counts = df[ALL_INPUT_FEATURES].isna().sum()
    unexpected_nulls = null_counts[
        (null_counts > 0) & (~null_counts.index.isin(STRUCTURAL_NULL_FEATURES))
    ]
    if not unexpected_nulls.empty:
        raise ValueError(f"Unexpected nulls found in clean dataset: {unexpected_nulls.to_dict()}")

    return df


def _build_candidate_specs(pos_weight: float) -> list[dict[str, Any]]:
    """Define 4 model families x 3 class-imbalance strategies = 12 benchmark candidates."""
    return [
        # Logistic Regression
        {
            "name": "LR_none",
            "family": "LogisticRegression",
            "imbalance": "none",
            "scale_numeric": True,
            "use_smote": False,
            "estimator": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        },
        {
            "name": "LR_balanced",
            "family": "LogisticRegression",
            "imbalance": "class_weight",
            "scale_numeric": True,
            "use_smote": False,
            "estimator": LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
            ),
        },
        {
            "name": "LR_SMOTE",
            "family": "LogisticRegression",
            "imbalance": "smote",
            "scale_numeric": True,
            "use_smote": True,
            "estimator": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        },
        # Random Forest
        {
            "name": "RF_none",
            "family": "RandomForest",
            "imbalance": "none",
            "scale_numeric": False,
            "use_smote": False,
            "estimator": RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
                n_jobs=4,
            ),
        },
        {
            "name": "RF_balanced",
            "family": "RandomForest",
            "imbalance": "class_weight",
            "scale_numeric": False,
            "use_smote": False,
            "estimator": RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=4,
            ),
        },
        {
            "name": "RF_SMOTE",
            "family": "RandomForest",
            "imbalance": "smote",
            "scale_numeric": True,
            "use_smote": True,
            "estimator": RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
                n_jobs=4,
            ),
        },
        # XGBoost
        {
            "name": "XGB_none",
            "family": "XGBoost",
            "imbalance": "none",
            "scale_numeric": False,
            "use_smote": False,
            "estimator": xgb.XGBClassifier(
                n_estimators=250,
                max_depth=4,
                learning_rate=0.04,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                n_jobs=4,
            ),
        },
        {
            "name": "XGB_scale_pos_weight",
            "family": "XGBoost",
            "imbalance": "class_weight",
            "scale_numeric": False,
            "use_smote": False,
            "estimator": xgb.XGBClassifier(
                n_estimators=250,
                max_depth=4,
                learning_rate=0.04,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                scale_pos_weight=pos_weight,
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                n_jobs=4,
            ),
        },
        {
            "name": "XGB_SMOTE",
            "family": "XGBoost",
            "imbalance": "smote",
            "scale_numeric": True,
            "use_smote": True,
            "estimator": xgb.XGBClassifier(
                n_estimators=250,
                max_depth=4,
                learning_rate=0.04,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                n_jobs=4,
            ),
        },
        # LightGBM
        {
            "name": "LGBM_none",
            "family": "LightGBM",
            "imbalance": "none",
            "scale_numeric": False,
            "use_smote": False,
            "estimator": lgb.LGBMClassifier(
                n_estimators=250,
                max_depth=5,
                num_leaves=23,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=30,
                random_state=RANDOM_STATE,
                verbosity=-1,
                n_jobs=4,
            ),
        },
        {
            "name": "LGBM_balanced",
            "family": "LightGBM",
            "imbalance": "class_weight",
            "scale_numeric": False,
            "use_smote": False,
            "estimator": lgb.LGBMClassifier(
                n_estimators=250,
                max_depth=5,
                num_leaves=23,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=30,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                verbosity=-1,
                n_jobs=4,
            ),
        },
        {
            "name": "LGBM_SMOTE",
            "family": "LightGBM",
            "imbalance": "smote",
            "scale_numeric": True,
            "use_smote": True,
            "estimator": lgb.LGBMClassifier(
                n_estimators=250,
                max_depth=5,
                num_leaves=23,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=30,
                random_state=RANDOM_STATE,
                verbosity=-1,
                n_jobs=4,
            ),
        },
    ]


def _run_cv_benchmark(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    selected_features: list[str],
    cv: StratifiedKFold,
) -> list[dict[str, Any]]:
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    specs = _build_candidate_specs(pos_weight)
    y_arr = y_train.to_numpy(dtype=int)
    rows: list[dict[str, Any]] = []

    print(
        f"{'Candidate':22s} | {'AUC':7s} | {'PR-AUC':7s} | {'Brier':7s} | "
        f"{'F1@0.5':7s} | {'BestF1':7s} | {'Th':5s} | {'Prec':6s} | {'Rec':6s} | {'Sec':5s}"
    )
    print("-" * 102)
    for spec in specs:
        t0 = time.perf_counter()
        pipe = build_full_pipeline(
            estimator=spec["estimator"],
            selected_features=selected_features,
            scale_numeric=spec["scale_numeric"],
            use_smote=spec["use_smote"],
            enable_engineering=True,
            random_state=RANDOM_STATE,
        )
        oof = cross_val_predict(
            pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        opt = optimize_decision_threshold(y_arr, oof)
        opt_th = opt["optimal_f1_threshold"]
        metrics_opt = compute_classification_metrics(y_arr, oof, threshold=opt_th)
        f1_05 = float(f1_score(y_arr, (oof >= 0.5).astype(int)))
        dt = time.perf_counter() - t0

        row = {
            "name": spec["name"],
            "family": spec["family"],
            "imbalance": spec["imbalance"],
            "cv_roc_auc": round(float(roc_auc_score(y_arr, oof)), 4),
            "cv_pr_auc": round(float(average_precision_score(y_arr, oof)), 4),
            "cv_brier": round(float(brier_score_loss(y_arr, oof)), 4),
            "cv_f1_at_0_5": round(f1_05, 4),
            "oof_best_threshold": opt_th,
            "oof_best_f1": metrics_opt["f1"],
            "oof_precision_at_best_th": metrics_opt["precision"],
            "oof_recall_at_best_th": metrics_opt["recall"],
            "runtime_sec": round(dt, 2),
        }
        rows.append(row)
        print(
            f"{row['name']:22s} | {row['cv_roc_auc']:.4f}  | {row['cv_pr_auc']:.4f}  | "
            f"{row['cv_brier']:.4f}  | {row['cv_f1_at_0_5']:.4f}  | {row['oof_best_f1']:.4f}  | "
            f"{row['oof_best_threshold']:.2f}  | {row['oof_precision_at_best_th']:.4f} | "
            f"{row['oof_recall_at_best_th']:.4f} | {row['runtime_sec']:4.1f}s"
        )

    rows.sort(key=lambda r: (r["cv_roc_auc"], r["cv_pr_auc"], -r["cv_brier"]), reverse=True)
    return rows


def _tune_boosting_challengers(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    selected_features: list[str],
    cv: StratifiedKFold,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
    """Tune XGBoost and LightGBM (unresampled) with RandomizedSearchCV + calibration check."""
    y_arr = y_train.to_numpy(dtype=int)

    search_configs = [
        {
            "family": "XGBoost",
            "base_estimator": xgb.XGBClassifier(
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                n_jobs=4,
            ),
            "param_distributions": {
                "classifier__n_estimators": [200, 300, 400, 500],
                "classifier__max_depth": [3, 4, 5],
                "classifier__learning_rate": [0.02, 0.03, 0.04, 0.05],
                "classifier__subsample": [0.7, 0.8, 0.9],
                "classifier__colsample_bytree": [0.6, 0.7, 0.8, 0.9],
                "classifier__min_child_weight": [1, 3, 5, 8],
                "classifier__reg_lambda": [1.0, 2.0, 5.0, 10.0],
                "classifier__reg_alpha": [0.0, 0.1, 0.5, 1.0],
            },
        },
        {
            "family": "LightGBM",
            "base_estimator": lgb.LGBMClassifier(
                random_state=RANDOM_STATE,
                verbosity=-1,
                n_jobs=4,
            ),
            "param_distributions": {
                "classifier__n_estimators": [200, 300, 400, 500],
                "classifier__max_depth": [3, 4, 5, 6],
                "classifier__num_leaves": [15, 23, 31, 47],
                "classifier__learning_rate": [0.02, 0.03, 0.04, 0.05],
                "classifier__subsample": [0.7, 0.8, 0.9],
                "classifier__subsample_freq": [1],
                "classifier__colsample_bytree": [0.6, 0.7, 0.8, 0.9],
                "classifier__min_child_samples": [20, 30, 50, 70],
                "classifier__reg_lambda": [0.0, 1.0, 3.0, 5.0],
                "classifier__reg_alpha": [0.0, 0.1, 0.5],
            },
        },
    ]

    tuning_summaries: list[dict[str, Any]] = []
    best_candidates: list[dict[str, Any]] = []

    for cfg in search_configs:
        t0 = time.perf_counter()
        pipe = build_full_pipeline(
            estimator=cfg["base_estimator"],
            selected_features=selected_features,
            scale_numeric=False,
            use_smote=False,
            enable_engineering=True,
            random_state=RANDOM_STATE,
        )
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=cfg["param_distributions"],
            n_iter=16,
            scoring="roc_auc",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        dt = time.perf_counter() - t0

        clean_params = {
            k.replace("classifier__", ""): v for k, v in search.best_params_.items()
        }
        best_est = search.best_estimator_.named_steps["classifier"]

        # Fresh 5-fold OOF evaluation of best tuned estimator
        tuned_pipe = build_full_pipeline(
            estimator=best_est,
            selected_features=selected_features,
            scale_numeric=False,
            use_smote=False,
            enable_engineering=True,
            random_state=RANDOM_STATE,
        )
        oof = cross_val_predict(
            tuned_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        opt = optimize_decision_threshold(y_arr, oof)
        m_opt = compute_classification_metrics(y_arr, oof, threshold=opt["optimal_f1_threshold"])

        summary = {
            "variant": f"{cfg['family']}_tuned",
            "family": cfg["family"],
            "calibration": "none",
            "best_params": clean_params,
            "cv_roc_auc": round(float(roc_auc_score(y_arr, oof)), 4),
            "cv_pr_auc": round(float(average_precision_score(y_arr, oof)), 4),
            "cv_brier": round(float(brier_score_loss(y_arr, oof)), 4),
            "oof_best_threshold": opt["optimal_f1_threshold"],
            "oof_best_f1": m_opt["f1"],
            "oof_precision": m_opt["precision"],
            "oof_recall": m_opt["recall"],
            "tuning_sec": round(dt, 2),
        }
        tuning_summaries.append(summary)
        best_candidates.append({"summary": summary, "estimator": best_est, "oof": oof})
        print(
            f"  [Tuned] {summary['variant']:22s} | AUC={summary['cv_roc_auc']:.4f} | "
            f"PR-AUC={summary['cv_pr_auc']:.4f} | Brier={summary['cv_brier']:.4f} | "
            f"BestF1={summary['oof_best_f1']:.4f} @ th={summary['oof_best_threshold']:.2f} "
            f"({summary['tuning_sec']:.1f}s)"
        )

    # Pick top tuned boosting family by CV ROC-AUC (tie-break: PR-AUC, -Brier)
    best_candidates.sort(
        key=lambda c: (c["summary"]["cv_roc_auc"], c["summary"]["cv_pr_auc"], -c["summary"]["cv_brier"]),
        reverse=True,
    )
    base_winner = best_candidates[0]
    winner = base_winner

    # Check probability calibration (sigmoid & isotonic) strictly on the uncalibrated base winner
    for method in ("sigmoid", "isotonic"):
        t0 = time.perf_counter()
        cal_est = CalibratedClassifierCV(
            estimator=clone(base_winner["estimator"]),
            method=method,
            cv=3,
        )
        cal_pipe = build_full_pipeline(
            estimator=cal_est,
            selected_features=selected_features,
            scale_numeric=False,
            use_smote=False,
            enable_engineering=True,
            random_state=RANDOM_STATE,
        )
        cal_oof = cross_val_predict(
            cal_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        opt = optimize_decision_threshold(y_arr, cal_oof)
        m_opt = compute_classification_metrics(y_arr, cal_oof, threshold=opt["optimal_f1_threshold"])
        cal_summary = {
            "variant": f"{base_winner['summary']['family']}_tuned_{method}",
            "family": base_winner["summary"]["family"],
            "calibration": method,
            "best_params": base_winner["summary"]["best_params"],
            "cv_roc_auc": round(float(roc_auc_score(y_arr, cal_oof)), 4),
            "cv_pr_auc": round(float(average_precision_score(y_arr, cal_oof)), 4),
            "cv_brier": round(float(brier_score_loss(y_arr, cal_oof)), 4),
            "oof_best_threshold": opt["optimal_f1_threshold"],
            "oof_best_f1": m_opt["f1"],
            "oof_precision": m_opt["precision"],
            "oof_recall": m_opt["recall"],
            "tuning_sec": round(time.perf_counter() - t0, 2),
        }
        tuning_summaries.append(cal_summary)
        print(
            f"  [Calib] {cal_summary['variant']:26s} | AUC={cal_summary['cv_roc_auc']:.4f} | "
            f"PR-AUC={cal_summary['cv_pr_auc']:.4f} | Brier={cal_summary['cv_brier']:.4f} | "
            f"BestF1={cal_summary['oof_best_f1']:.4f} @ th={cal_summary['oof_best_threshold']:.2f} "
            f"({cal_summary['tuning_sec']:.1f}s)"
        )
        # Adopt calibration only if it improves Brier score over current winner without losing ROC-AUC vs base
        if (
            cal_summary["cv_brier"] < winner["summary"]["cv_brier"] - 0.0005
            and cal_summary["cv_roc_auc"] >= base_winner["summary"]["cv_roc_auc"] - 0.001
        ):
            winner = {"summary": cal_summary, "estimator": cal_est, "oof": cal_oof}

    return winner, tuning_summaries, winner["oof"]


def _verify_mlops_handoff(
    manifest: dict[str, Any],
    decision_threshold: float,
    df_full: pd.DataFrame,
) -> dict[str, Any]:
    """Run fresh-load MLOps handoff checks matching docs/TEAM_CONTRACT.md."""
    size_mb = CHURN_PIPELINE_PATH.stat().st_size / (1024 * 1024)
    assert size_mb < 50.0, f"churn_pipeline.joblib exceeds 50 MB limit ({size_mb:.2f} MB)"

    pipe = joblib.load(CHURN_PIPELINE_PATH)
    ref = pd.read_parquet(REFERENCE_DATA_PATH)
    X_ref = ref.drop(columns=[TARGET_COL])
    y_ref = ref[TARGET_COL].to_numpy(dtype=int)

    probs = pipe.predict_proba(X_ref)[:, 1]
    preds = pipe.predict(X_ref)
    assert np.all((probs >= 0.0) & (probs <= 1.0)), "Probabilities out of [0, 1]"
    assert np.array_equal(preds, (probs >= float(decision_threshold)).astype(int)), (
        "predict() does not match predict_proba() >= decision_threshold"
    )

    reloaded_metrics = compute_classification_metrics(y_ref, probs, threshold=decision_threshold)
    bm = manifest["churn_config"]["baseline_metrics"]
    for key in ("roc_auc", "precision", "recall", "f1"):
        diff = abs(reloaded_metrics[key] - bm[key])
        assert diff < 1e-4, f"Manifest mismatch on {key}: {reloaded_metrics[key]} vs {bm[key]}"

    # Validate every observed non-null value lies within manifest [min, max] / choices
    for feat in manifest["features"]:
        col = feat["name"]
        if col not in df_full.columns:
            # Skip segmentation-only derived features not present in bank_churn_clean.parquet
            continue
        non_null = df_full[col].dropna()
        if "choices" in feat:
            allowed = set(feat["choices"])
            observed = set(non_null.astype(str).unique()) if feat["dtype"] == "category" else set(non_null.unique())
            assert observed.issubset(allowed), f"Manifest choices missing values for {col}: {observed - allowed}"
        else:
            assert float(non_null.min()) >= float(feat["min"]) - 1e-9, f"{col} min below manifest bound"
            assert float(non_null.max()) <= float(feat["max"]) + 1e-9, f"{col} max above manifest bound"

    # Validate manifest default profile consistency (churn inputs only) and score it through reloaded pipeline
    defaults = {
        feat["name"]: feat["default"]
        for feat in manifest["features"]
        if "churn" in feat.get("used_by", [])
    }
    assert abs(
        defaults["net_spending"] - (defaults["gross_purchase_amount"] + defaults["total_refund_amount"])
    ) < 1e-6, "Default net_spending != gross_purchase_amount + total_refund_amount"
    assert defaults["app_logins_12m"] > 0 and defaults["avg_session_duration_sec_mean"] is not None, (
        "Default avg_session_duration_sec_mean must be non-null when app_logins_12m > 0"
    )
    assert defaults["ticket_count_12m"] == 0 and defaults["avg_resolution_hours"] is None, (
        "Default avg_resolution_hours must be null when ticket_count_12m == 0"
    )
    row_default = pd.DataFrame([defaults])
    p_default = float(pipe.predict_proba(row_default)[0, 1])
    y_default = int(pipe.predict(row_default)[0])
    assert 0.0 <= p_default <= 1.0 and y_default in (0, 1)

    # Validate Q4-opened customer trend neutrality (eligible_months_2025 <= 3)
    row_q4 = row_default.copy()
    row_q4["eligible_months_2025"] = 2
    row_q4["tx_count_q1q3"] = 0
    row_q4["tx_count_12m"] = 10
    row_q4["tx_count_q4"] = 10
    row_q4["app_logins_12m"] = 20
    row_q4["app_logins_q4"] = 20
    fe_q4 = pipe.named_steps["engineer"].transform(row_q4)
    assert float(fe_q4["tx_trend_ratio"].iloc[0]) == 1.0
    assert float(fe_q4["tx_trend_diff"].iloc[0]) == 0.0
    assert float(fe_q4["login_trend_ratio"].iloc[0]) == 1.0
    assert float(fe_q4["login_trend_diff"].iloc[0]) == 0.0

    # 1-row smoke tests: typical customer, Web Only w/ structural nulls, unseen category fallback
    row_std = X_ref.iloc[[0]].copy()
    p_std = float(pipe.predict_proba(row_std)[0, 1])
    y_std = int(pipe.predict(row_std)[0])
    assert 0.0 <= p_std <= 1.0 and y_std in (0, 1)

    row_web = X_ref.iloc[[0]].copy()
    row_web["device_os"] = "Web Only"
    row_web["app_logins_12m"] = 0
    row_web["app_logins_q4"] = 0
    row_web["app_logins_monthly_avg"] = 0.0
    row_web["failed_logins_12m"] = 0
    row_web["avg_session_duration_sec_mean"] = None
    row_web["avg_resolution_hours"] = None
    p_web = float(pipe.predict_proba(row_web)[0, 1])
    y_web = int(pipe.predict(row_web)[0])
    assert 0.0 <= p_web <= 1.0 and y_web in (0, 1)

    row_unseen = X_ref.iloc[[0]].copy()
    row_unseen["country"] = "Netherlands"
    row_unseen["device_os"] = "HarmonyOS"
    row_unseen["branch_region"] = "North Holland"
    p_unseen = float(pipe.predict_proba(row_unseen)[0, 1])
    y_unseen = int(pipe.predict(row_unseen)[0])
    assert 0.0 <= p_unseen <= 1.0 and y_unseen in (0, 1)

    return {
        "pipeline_size_mb": round(size_mb, 3),
        "reference_rows": int(len(ref)),
        "reference_cols": int(ref.shape[1]),
        "smoke_default_profile_prob": round(p_default, 4),
        "smoke_typical_prob": round(p_std, 4),
        "smoke_web_only_nulls_prob": round(p_web, 4),
        "smoke_unseen_category_prob": round(p_unseen, 4),
        "manifest_bounds_valid": True,
        "manifest_defaults_consistent": True,
        "q4_trend_neutrality_verified": True,
        "predict_matches_threshold": True,
        "manifest_metrics_aligned": True,
    }


def main() -> int:
    t_start = time.perf_counter()
    print("=== Module 4 & 5A: Churn Feature Engineering & Classification Pipeline ===")

    df = _load_and_validate_dataset()
    print(
        f"[Step 1] Loaded bank_churn_clean.parquet: {df.shape[0]:,} rows x {df.shape[1]} cols "
        f"(churn rate = {df[TARGET_COL].mean():.4%})"
    )

    X = df[ALL_INPUT_FEATURES].copy()
    y = df[TARGET_COL].astype(int).copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(
        f"[Step 2] Stratified 80/20 split (seed={RANDOM_STATE}): "
        f"train={len(X_train):,} (churn={y_train.mean():.4%}), "
        f"test={len(X_test):,} (churn={y_test.mean():.4%})"
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # Module 4: Train-only collinearity, rankings, and 4-way feature ablation
    print("\n[Step 3] Module 4 — Train-only Collinearity Audit & Feature Selection")
    fe_audit = ChurnFeatureEngineer(enable_engineering=True)
    X_tr_eng = fe_audit.fit_transform(X_train)
    collinear_pairs = find_high_collinearity_pairs(X_tr_eng, threshold=0.90)
    print(f"  -> Found {len(collinear_pairs)} numeric pairs with |r| >= 0.90 on X_train")

    feature_rankings = compute_feature_rankings(X_train, y_train, random_state=RANDOM_STATE)
    top5 = [f"{r['feature']} ({r['perm_auc_mean']:+.4f})" for r in feature_rankings[:5]]
    print(f"  -> Top 5 OOF permutation AUC features: {', '.join(top5)}")

    ablation_results = run_feature_set_ablation(X_train, y_train, random_state=RANDOM_STATE)
    for r in ablation_results:
        print(
            f"  -> [{r['model']:18s}] {r['feature_set']:26s} ({r['num_features']:2d} feats): "
            f"AUC={r['cv_roc_auc']:.4f} | PR-AUC={r['cv_pr_auc']:.4f} | Brier={r['cv_brier']:.4f}"
        )

    # Verify selected_engineered does not degrade XGBoost CV ROC-AUC by > 0.005 vs all_engineered
    xgb_all = next(
        r["cv_roc_auc"]
        for r in ablation_results
        if r["feature_set"] == "all_engineered" and r["model"] == "XGBoost"
    )
    xgb_sel = next(
        r["cv_roc_auc"]
        for r in ablation_results
        if r["feature_set"] == "selected_engineered" and r["model"] == "XGBoost"
    )
    feature_sets = get_feature_sets()
    if xgb_all - xgb_sel <= 0.005:
        chosen_set_name = "selected_engineered"
    else:
        chosen_set_name = "all_engineered"
    selected_features = feature_sets[chosen_set_name]["columns"]
    print(
        f"  -> Chosen feature set: '{chosen_set_name}' ({len(selected_features)} features; "
        f"XGB delta vs all_engineered = {xgb_sel - xgb_all:+.4f})"
    )

    # Module 5A: 12-candidate 5-fold CV benchmark
    print("\n[Step 4] Module 5A — 5-Fold Stratified CV Leaderboard (4 families x 3 strategies)")
    cv_leaderboard = _run_cv_benchmark(X_train, y_train, selected_features, cv)

    # Hyperparameter tuning + probability calibration check
    print("\n[Step 5] Hyperparameter Tuning & Probability Calibration Check (X_train only)")
    winner, tuning_summaries, winner_oof = _tune_boosting_challengers(
        X_train, y_train, selected_features, cv
    )
    oof_threshold_info = optimize_decision_threshold(y_train.to_numpy(dtype=int), winner_oof)
    best_threshold = oof_threshold_info["optimal_f1_threshold"]
    print(
        f"\n  -> Selected Champion: {winner['summary']['variant']} | "
        f"CV ROC-AUC={winner['summary']['cv_roc_auc']:.4f} | "
        f"OOF-optimal F1 threshold={best_threshold:.2f} (F1={oof_threshold_info['optimal_f1_score']:.4f})"
    )

    # Fit final end-to-end pipeline on full X_train (8,000 rows)
    print("\n[Step 6] Fitting final end-to-end pipeline on full X_train (8,000 rows)...")
    final_pipeline = build_full_pipeline(
        estimator=winner["estimator"],
        selected_features=selected_features,
        scale_numeric=False,
        use_smote=False,
        enable_engineering=True,
        threshold=best_threshold,
        random_state=RANDOM_STATE,
    )
    final_pipeline.fit(X_train, y_train)

    # Evaluate ONCE on untouched held-out X_test (2,000 rows)
    print("[Step 7] Evaluating ONCE on untouched held-out X_test (2,000 rows)...")
    test_probs = final_pipeline.predict_proba(X_test)[:, 1]
    test_metrics_opt = compute_classification_metrics(y_test, test_probs, threshold=best_threshold)
    test_metrics_05 = compute_classification_metrics(y_test, test_probs, threshold=0.50)
    oof_f2_th = oof_threshold_info["optimal_f2_threshold"]
    eval_thresholds = sorted({0.20, 0.25, 0.30, best_threshold, oof_f2_th, 0.40, 0.50})
    test_sensitivity = compute_threshold_sensitivity(y_test, test_probs, thresholds=eval_thresholds)
    decile_lift = compute_decile_lift_table(y_test, test_probs, n_bins=10)
    subgroup_metrics = compute_subgroup_metrics(X_test, y_test, test_probs, threshold=best_threshold)

    print(
        f"  -> Test @ th={best_threshold:.2f}: ROC-AUC={test_metrics_opt['roc_auc']:.4f} | "
        f"PR-AUC={test_metrics_opt['pr_auc']:.4f} | Brier={test_metrics_opt['brier_score']:.4f} | "
        f"Precision={test_metrics_opt['precision']:.4f} | Recall={test_metrics_opt['recall']:.4f} | "
        f"F1={test_metrics_opt['f1']:.4f}"
    )
    print(
        f"  -> Test @ th=0.50: Precision={test_metrics_05['precision']:.4f} | "
        f"Recall={test_metrics_05['recall']:.4f} | F1={test_metrics_05['f1']:.4f}"
    )
    print(
        f"  -> Top 10% Lift={decile_lift[0]['lift']:.2f}x "
        f"(captures {decile_lift[0]['cum_churn_capture_pct']:.1f}% churners) | "
        f"Top 20% captures {decile_lift[1]['cum_churn_capture_pct']:.1f}% churners | "
        f"Top 30% captures {decile_lift[2]['cum_churn_capture_pct']:.1f}% churners"
    )

    # Test-set permutation importance on raw input features (for business interpretability)
    raw_pi = permutation_importance(
        final_pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    test_perm_importance = sorted(
        [
            {
                "feature": col,
                "importance_mean": round(float(raw_pi.importances_mean[i]), 5),
                "importance_std": round(float(raw_pi.importances_std[i]), 5),
            }
            for i, col in enumerate(ALL_INPUT_FEATURES)
        ],
        key=lambda r: r["importance_mean"],
        reverse=True,
    )

    # Save handoff artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(final_pipeline, CHURN_PIPELINE_PATH, compress=3)
    ref_df = X_test.copy()
    ref_df[TARGET_COL] = y_test.to_numpy(dtype=int)
    ref_df.to_parquet(REFERENCE_DATA_PATH, index=False)

    manifest = build_model_manifest(
        df_full=df,
        test_metrics=test_metrics_opt,
        decision_threshold=best_threshold,
        used_by_churn_features=ALL_INPUT_FEATURES,
    )

    print("\n[Step 8] Running MLOps Handoff Verification Suite...")
    handoff_checks = _verify_mlops_handoff(manifest, decision_threshold=best_threshold, df_full=df)
    print(f"  -> [PASS] {json.dumps(handoff_checks)}")

    elapsed = round(time.perf_counter() - t_start, 2)
    experiment_results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "python_version": sys.version.split()[0],
        "random_state": RANDOM_STATE,
        "dataset": {
            "path": str(CLEAN_DATA_PATH.relative_to(CLEAN_DATA_PATH.parents[2])).replace("\\", "/"),
            "rows_total": int(len(df)),
            "cols_total": int(df.shape[1]),
            "input_features_count": len(ALL_INPUT_FEATURES),
            "churn_rate_total": round(float(y.mean()), 4),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_churn_rate": round(float(y_train.mean()), 4),
            "test_churn_rate": round(float(y_test.mean()), 4),
        },
        "module_4_feature_engineering": {
            "chosen_feature_set": chosen_set_name,
            "selected_features_count": len(selected_features),
            "selected_features": selected_features,
            "pruned_features": REDUNDANT_OR_LOW_SIGNAL_FEATURES if chosen_set_name == "selected_engineered" else [],
            "collinear_pairs_ge_0_90": collinear_pairs,
            "feature_rankings_train_only": feature_rankings,
            "ablation_results": ablation_results,
        },
        "module_5a_modeling": {
            "cv_leaderboard": cv_leaderboard,
            "tuning_summaries": tuning_summaries,
            "champion": winner["summary"],
            "oof_threshold_analysis": oof_threshold_info,
            "test_metrics_at_optimal_threshold": test_metrics_opt,
            "test_metrics_at_default_0_5": test_metrics_05,
            "test_threshold_sensitivity": test_sensitivity,
            "decile_lift_table": decile_lift,
            "subgroup_metrics": subgroup_metrics,
            "test_permutation_importance_raw_inputs": test_perm_importance,
        },
        "handoff_verification": handoff_checks,
        "runtime_seconds": elapsed,
        "limitations": (
            "Synthetic behavioral histories are backward-conditioned on the static Kaggle churn label; "
            "Q1 2026 is a hypothetical prediction horizon, not verified future churn ground truth."
        ),
    }

    with EXPERIMENT_RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(experiment_results, f, indent=2)

    print(f"\nDone in {elapsed:.1f}s. Artifacts saved:")
    print(f"  - {CHURN_PIPELINE_PATH} ({handoff_checks['pipeline_size_mb']} MB)")
    print(f"  - {REFERENCE_DATA_PATH} ({len(ref_df):,} rows x {ref_df.shape[1]} cols)")
    print(f"  - {MANIFEST_PATH}")
    print(f"  - {EXPERIMENT_RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
