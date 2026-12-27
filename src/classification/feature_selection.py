"""Train-only collinearity audit, feature importance ranking, and ablation utilities."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

from src.classification.config import (
    ALL_INPUT_FEATURES,
    BASE_KAGGLE_FEATURES,
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    RANDOM_STATE,
)
from src.classification.features import ChurnFeatureEngineer, ENGINEERED_FEATURE_NAMES
from src.classification.pipeline import build_full_pipeline

# Redundant raw totals replaced by normalized rates/ratios + high-cardinality region within country
REDUNDANT_OR_LOW_SIGNAL_FEATURES: list[str] = [
    "branch_region",
    "gross_purchase_amount",
    "tx_count_12m",
    "tx_count_q1q3",
    "tx_monthly_avg",
    "app_logins_12m",
    "app_logins_q1q3",
    "app_logins_monthly_avg",
]


def get_feature_sets() -> dict[str, dict[str, Any]]:
    """Return the 4 canonical feature sets for Module 4 ablation experiments."""
    all_eng = ALL_INPUT_FEATURES + ENGINEERED_FEATURE_NAMES
    selected_eng = [c for c in all_eng if c not in REDUNDANT_OR_LOW_SIGNAL_FEATURES]
    return {
        "kaggle_only": {
            "columns": list(BASE_KAGGLE_FEATURES),
            "enable_engineering": False,
            "description": "10 base Kaggle demographic & account features",
        },
        "kaggle_plus_synthetic_raw": {
            "columns": list(ALL_INPUT_FEATURES),
            "enable_engineering": False,
            "description": "35 bank_churn_clean.parquet input features (no engineered ratios)",
        },
        "all_engineered": {
            "columns": all_eng,
            "enable_engineering": True,
            "description": f"{len(all_eng)} features (35 raw + {len(ENGINEERED_FEATURE_NAMES)} engineered)",
        },
        "selected_engineered": {
            "columns": selected_eng,
            "enable_engineering": True,
            "description": (
                f"{len(selected_eng)} parsimonious features (pruning high-collinearity raw totals "
                "and high-cardinality branch_region)"
            ),
        },
    }


def find_high_collinearity_pairs(
    df_engineered: pd.DataFrame,
    threshold: float = 0.90,
) -> list[dict[str, Any]]:
    """Find numeric feature pairs with |Pearson r| >= threshold (train set only)."""
    num_cols = [c for c in df_engineered.columns if c not in CATEGORICAL_FEATURES]
    corr = df_engineered[num_cols].corr().abs()
    pairs: list[dict[str, Any]] = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr.iloc[i, j])
            if np.isfinite(val) and val >= threshold:
                pairs.append(
                    {
                        "feature_a": cols[i],
                        "feature_b": cols[j],
                        "abs_corr": round(val, 4),
                    }
                )
    pairs.sort(key=lambda r: r["abs_corr"], reverse=True)
    return pairs


def compute_feature_rankings(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
    n_repeats: int = 5,
) -> list[dict[str, Any]]:
    """Rank all engineered features using train-only Mutual Information & OOF permutation importance."""
    fe = ChurnFeatureEngineer(enable_engineering=True)
    X_fe = fe.fit_transform(X_train)
    all_cols = list(X_fe.columns)

    # 1. Mutual Information on imputed numeric + ordinal-encoded categoricals
    X_mi = X_fe.copy()
    discrete_mask = np.zeros(len(all_cols), dtype=bool)
    for idx, col in enumerate(all_cols):
        if col in CATEGORICAL_FEATURES:
            codes, _ = pd.factorize(X_mi[col].fillna("Missing"))
            X_mi[col] = codes
            discrete_mask[idx] = True
        else:
            med = float(X_mi[col].median()) if X_mi[col].notna().any() else 0.0
            X_mi[col] = X_mi[col].fillna(med)

    mi_scores = mutual_info_classif(
        X_mi.to_numpy(dtype=float),
        y_train.to_numpy(dtype=int),
        discrete_features=discrete_mask,
        random_state=random_state,
    )

    # 2. Out-of-fold permutation importance with a lightweight LightGBM model
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=random_state)
    perm_matrix = np.zeros((CV_FOLDS, len(all_cols)), dtype=float)

    for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(X_fe, y_train)):
        X_tr_f, y_tr_f = X_fe.iloc[tr_idx], y_train.iloc[tr_idx]
        X_va_f, y_va_f = X_fe.iloc[va_idx], y_train.iloc[va_idx]

        clf = lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=5,
            num_leaves=23,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=30,
            random_state=random_state + fold_idx,
            verbosity=-1,
            n_jobs=4,
        )
        # Fit & measure permutation importance in engineered column space (strictly per fold)
        raw_pipe = build_full_pipeline(
            estimator=clf,
            selected_features=all_cols,
            scale_numeric=False,
            use_smote=False,
            enable_engineering=False,
            random_state=random_state + fold_idx,
        )
        raw_pipe.fit(X_tr_f, y_tr_f)
        pi = permutation_importance(
            raw_pipe,
            X_va_f,
            y_va_f,
            scoring="roc_auc",
            n_repeats=n_repeats,
            random_state=random_state + fold_idx,
            n_jobs=1,
        )
        perm_matrix[fold_idx] = pi.importances_mean

    perm_mean = perm_matrix.mean(axis=0)
    perm_std = perm_matrix.std(axis=0)

    rankings: list[dict[str, Any]] = []
    for idx, col in enumerate(all_cols):
        rankings.append(
            {
                "feature": col,
                "is_engineered": col in ENGINEERED_FEATURE_NAMES,
                "kept_in_selected": col not in REDUNDANT_OR_LOW_SIGNAL_FEATURES,
                "mutual_info": round(float(mi_scores[idx]), 5),
                "perm_auc_mean": round(float(perm_mean[idx]), 5),
                "perm_auc_std": round(float(perm_std[idx]), 5),
            }
        )
    rankings.sort(key=lambda r: r["perm_auc_mean"], reverse=True)
    return rankings


def run_feature_set_ablation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> list[dict[str, Any]]:
    """Evaluate 4 feature sets with 5-fold Stratified CV on X_train (LR & XGBoost)."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=random_state)
    feature_sets = get_feature_sets()
    y_arr = y_train.to_numpy(dtype=int)
    results: list[dict[str, Any]] = []

    for set_name, spec in feature_sets.items():
        cols = spec["columns"]
        eng_flag = spec["enable_engineering"]

        for model_label, scale_num, est in [
            (
                "LogisticRegression",
                True,
                LogisticRegression(max_iter=1000, random_state=random_state),
            ),
            (
                "XGBoost",
                False,
                xgb.XGBClassifier(
                    n_estimators=250,
                    max_depth=4,
                    learning_rate=0.04,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=2.0,
                    random_state=random_state,
                    eval_metric="logloss",
                    n_jobs=4,
                ),
            ),
        ]:
            pipe = build_full_pipeline(
                estimator=est,
                selected_features=cols,
                scale_numeric=scale_num,
                use_smote=False,
                enable_engineering=eng_flag,
                random_state=random_state,
            )
            oof = cross_val_predict(
                pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
            )[:, 1]
            results.append(
                {
                    "feature_set": set_name,
                    "num_features": len(cols),
                    "model": model_label,
                    "cv_roc_auc": round(float(roc_auc_score(y_arr, oof)), 4),
                    "cv_pr_auc": round(float(average_precision_score(y_arr, oof)), 4),
                    "cv_brier": round(float(brier_score_loss(y_arr, oof)), 4),
                    "cv_f1_at_0_5": round(float(f1_score(y_arr, (oof >= 0.5).astype(int))), 4),
                }
            )
    return results
