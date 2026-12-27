"""Evaluation metrics, threshold optimization, decile lift, and subgroup audits."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute comprehensive binary classification metrics at a given threshold."""
    y_t = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    y_pred = (p >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_t, p)), 4),
        "pr_auc": round(float(average_precision_score(y_t, p)), 4),
        "brier_score": round(float(brier_score_loss(y_t, p)), 4),
        "precision": round(float(precision_score(y_t, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_t, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_t, y_pred, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y_t, y_pred, beta=2.0, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_t, y_pred)), 4),
        "positive_rate_pred": round(float(y_pred.mean()), 4),
        "positive_rate_true": round(float(y_t.mean()), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def compute_threshold_sensitivity(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    thresholds: list[float],
) -> list[dict[str, Any]]:
    """Evaluate classification metrics at a fixed, pre-selected list of thresholds."""
    unique_ths = sorted({round(float(th), 2) for th in thresholds})
    return [compute_classification_metrics(y_true, y_prob, threshold=th) for th in unique_ths]


def optimize_decision_threshold(
    y_true: np.ndarray | pd.Series,
    y_oof_prob: np.ndarray,
    grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """Find F1-optimal and F2-optimal thresholds strictly from OOF probabilities."""
    y_t = np.asarray(y_true, dtype=int)
    p = np.asarray(y_oof_prob, dtype=float)
    if grid is None:
        grid = np.linspace(0.15, 0.75, 121)

    best_f1_th, best_f1 = 0.5, -1.0
    best_f2_th, best_f2 = 0.5, -1.0

    for th in grid:
        y_pred = (p >= th).astype(int)
        f1 = f1_score(y_t, y_pred, zero_division=0)
        f2 = fbeta_score(y_t, y_pred, beta=2.0, zero_division=0)
        if f1 > best_f1:
            best_f1, best_f1_th = f1, float(th)
        if f2 > best_f2:
            best_f2, best_f2_th = f2, float(th)

    opt_th = round(best_f1_th, 2)
    f2_th = round(best_f2_th, 2)

    sensitivity = compute_threshold_sensitivity(y_t, p, [0.20, 0.25, 0.30, opt_th, 0.40, 0.50])

    return {
        "optimal_f1_threshold": opt_th,
        "optimal_f1_score": round(float(f1_score(y_t, (p >= opt_th).astype(int), zero_division=0)), 4),
        "optimal_f2_threshold": f2_th,
        "optimal_f2_score": round(float(fbeta_score(y_t, (p >= f2_th).astype(int), beta=2.0, zero_division=0)), 4),
        "sensitivity_table": sensitivity,
    }


def compute_decile_lift_table(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    """Build ranked decile lift and cumulative churn capture table for targeting ROI."""
    df_rank = pd.DataFrame(
        {
            "y_true": np.asarray(y_true, dtype=int),
            "y_prob": np.asarray(y_prob, dtype=float),
        }
    ).sort_values("y_prob", ascending=False, kind="mergesort").reset_index(drop=True)

    total_n = len(df_rank)
    total_pos = max(int(df_rank["y_true"].sum()), 1)
    base_rate = total_pos / max(total_n, 1)

    df_rank["decile"] = np.floor(np.arange(total_n) * n_bins / total_n).astype(int) + 1
    rows: list[dict[str, Any]] = []
    cum_n = 0
    cum_pos = 0

    for d in range(1, n_bins + 1):
        grp = df_rank[df_rank["decile"] == d]
        n_d = len(grp)
        pos_d = int(grp["y_true"].sum())
        cum_n += n_d
        cum_pos += pos_d
        rate_d = pos_d / max(n_d, 1)
        cum_rate = cum_pos / max(cum_n, 1)
        rows.append(
            {
                "decile": int(d),
                "customers": int(n_d),
                "cum_pct_targeted": round(100.0 * cum_n / max(total_n, 1), 1),
                "min_prob": round(float(grp["y_prob"].min()), 4),
                "max_prob": round(float(grp["y_prob"].max()), 4),
                "churners": int(pos_d),
                "churn_rate": round(float(rate_d), 4),
                "lift": round(float(rate_d / base_rate), 2),
                "cum_churn_capture_pct": round(100.0 * cum_pos / total_pos, 1),
                "cum_lift": round(float(cum_rate / base_rate), 2),
            }
        )
    return rows


def compute_subgroup_metrics(
    df_features: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float,
    group_cols: tuple[str, ...] = ("country", "gender", "device_os", "products_number"),
) -> dict[str, list[dict[str, Any]]]:
    """Audit churn model discrimination and calibration across key customer segments."""
    y_t = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    y_pred = (p >= float(threshold)).astype(int)

    results: dict[str, list[dict[str, Any]]] = {}
    for col in group_cols:
        if col not in df_features.columns:
            continue
        tmp = pd.DataFrame(
            {
                "group": df_features[col].astype(str).to_numpy(),
                "y_true": y_t,
                "y_prob": p,
                "y_pred": y_pred,
            }
        )
        col_rows: list[dict[str, Any]] = []
        for g_val, grp in tmp.groupby("group", sort=True):
            gt = grp["y_true"].to_numpy()
            gp = grp["y_prob"].to_numpy()
            gd = grp["y_pred"].to_numpy()
            auc = float(roc_auc_score(gt, gp)) if len(np.unique(gt)) > 1 else None
            col_rows.append(
                {
                    "group": str(g_val),
                    "count": int(len(grp)),
                    "actual_churn_rate": round(float(gt.mean()), 4),
                    "mean_pred_prob": round(float(gp.mean()), 4),
                    "pred_churn_rate": round(float(gd.mean()), 4),
                    "roc_auc": round(auc, 4) if auc is not None else None,
                    "precision": round(float(precision_score(gt, gd, zero_division=0)), 4),
                    "recall": round(float(recall_score(gt, gd, zero_division=0)), 4),
                    "f1": round(float(f1_score(gt, gd, zero_division=0)), 4),
                }
            )
        results[col] = col_rows
    return results
