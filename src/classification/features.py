"""Joblib-safe feature engineering, column selection, and preprocessing transformers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.classification.config import (
    ALL_INPUT_FEATURES,
    CATEGORICAL_FEATURES,
    ID_COL,
    NUMERIC_INPUT_FEATURES,
    TARGET_COL,
)

ENGINEERED_FEATURE_NAMES: list[str] = [
    # Declining transaction trend
    "tx_q4_monthly_rate",
    "tx_q1q3_monthly_rate",
    "tx_q4_share",
    "tx_trend_ratio",
    "tx_trend_diff",
    # Declining mobile app login trend
    "app_logins_q1q3",
    "login_q4_monthly_rate",
    "login_q1q3_monthly_rate",
    "login_q4_share",
    "login_trend_ratio",
    "login_trend_diff",
    # RFM & monetary ratios (keeping deposit inflow separate from spending)
    "net_spend_per_tx",
    "net_spend_monthly",
    "refund_rate",
    "deposit_to_spend_ratio",
    "balance_to_salary_ratio",
    "balance_per_product",
    "log_recency",
    "log_net_spending",
    "log_balance",
    # Digital engagement & support friction
    "digital_tx_share",
    "failed_login_rate",
    "ticket_escalation_rate",
    "tickets_per_month",
    # Structural-null indicators & non-linear banking risk interactions
    "is_zero_balance",
    "has_mobile_session",
    "has_closed_ticket",
    "is_web_only",
    "is_single_product",
    "is_high_product_risk",
    "age_midlife_distance",
    "is_inactive_older",
    "age_x_products",
    "age_x_inactive",
    "tenure_to_age_ratio",
]


def _ensure_dataframe(X: Any) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X.copy()
    if isinstance(X, dict):
        # Single-row dict or column mapping
        if any(isinstance(v, (list, tuple, np.ndarray, pd.Series)) for v in X.values()):
            return pd.DataFrame(X)
        return pd.DataFrame([X])
    return pd.DataFrame(X)


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless, leakage-free domain feature engineer for digital bank churn.

    Normalizes nullable pandas dtypes (e.g. ``string[python]`` ``<NA>``) so
    downstream scikit-learn imputers and encoders work identically on parquet
    datasets and JSON-derived single-row DataFrames from FastAPI.
    """

    def __init__(self, enable_engineering: bool = True) -> None:
        self.enable_engineering = enable_engineering

    def fit(self, X: Any, y: Any = None) -> "ChurnFeatureEngineer":
        _ = _ensure_dataframe(X)
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        out = _ensure_dataframe(X)

        # Drop identifier or target if accidentally included at inference/training time
        drop_cols = [c for c in (ID_COL, TARGET_COL) if c in out.columns]
        if drop_cols:
            out = out.drop(columns=drop_cols)

        # Ensure all expected input columns exist (optional/structural nulls default to NaN)
        for col in ALL_INPUT_FEATURES:
            if col not in out.columns:
                out[col] = np.nan

        # Normalize numeric columns to float64 (safe for None / pd.NA / strings)
        for col in NUMERIC_INPUT_FEATURES:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float64)

        # Normalize categorical columns to plain object dtype with np.nan (never pd.NA)
        for col in CATEGORICAL_FEATURES:
            s = out[col].astype("object")
            out[col] = s.where(pd.notna(s), np.nan)

        if not self.enable_engineering:
            return out

        elig_m = out["eligible_months_2025"].fillna(12.0).clip(lower=1.0)
        has_q1q3_history = elig_m > 3.0
        q4_m = np.minimum(elig_m, 3.0).clip(lower=1.0)
        q1q3_m_safe = np.where(has_q1q3_history, elig_m - 3.0, 1.0)

        # 1. Declining transaction trend (Q4 vs Q1-Q3 normalized per eligible month)
        # Customers opened in Q4 (eligible_months_2025 <= 3) lack Q1-Q3 baseline; assign neutral trend.
        tx_12m = out["tx_count_12m"]
        tx_q4 = out["tx_count_q4"]
        tx_q1q3 = out["tx_count_q1q3"]
        out["tx_q4_monthly_rate"] = tx_q4 / q4_m
        out["tx_q1q3_monthly_rate"] = np.where(
            has_q1q3_history,
            tx_q1q3 / q1q3_m_safe,
            out["tx_q4_monthly_rate"],
        )
        out["tx_q4_share"] = np.where(tx_12m > 0, tx_q4 / np.maximum(tx_12m, 1.0), 0.0)
        out["tx_trend_ratio"] = np.where(
            has_q1q3_history,
            (out["tx_q4_monthly_rate"] + 0.1) / (out["tx_q1q3_monthly_rate"] + 0.1),
            1.0,
        )
        out["tx_trend_diff"] = np.where(
            has_q1q3_history,
            out["tx_q4_monthly_rate"] - out["tx_q1q3_monthly_rate"],
            0.0,
        )

        # 2. Declining mobile app login trend
        app_12m = out["app_logins_12m"]
        app_q4 = out["app_logins_q4"]
        out["app_logins_q1q3"] = np.maximum(app_12m - app_q4, 0.0)
        out["login_q4_monthly_rate"] = app_q4 / q4_m
        out["login_q1q3_monthly_rate"] = np.where(
            has_q1q3_history,
            out["app_logins_q1q3"] / q1q3_m_safe,
            out["login_q4_monthly_rate"],
        )
        out["login_q4_share"] = np.where(app_12m > 0, app_q4 / np.maximum(app_12m, 1.0), 0.0)
        out["login_trend_ratio"] = np.where(
            has_q1q3_history,
            (out["login_q4_monthly_rate"] + 0.1) / (out["login_q1q3_monthly_rate"] + 0.1),
            1.0,
        )
        out["login_trend_diff"] = np.where(
            has_q1q3_history,
            out["login_q4_monthly_rate"] - out["login_q1q3_monthly_rate"],
            0.0,
        )

        # 3. RFM & monetary ratios (strictly keeping deposit inflow separate from spending)
        net_spend = out["net_spending"]
        gross_purchase = out["gross_purchase_amount"]
        total_refund = out["total_refund_amount"]
        deposit = out["total_deposit_inflow"]
        balance = out["balance"]
        salary = out["estimated_salary"]
        products = out["products_number"]

        out["net_spend_per_tx"] = np.where(tx_12m > 0, net_spend / np.maximum(tx_12m, 1.0), 0.0)
        out["net_spend_monthly"] = net_spend / elig_m
        out["refund_rate"] = np.where(
            gross_purchase > 0,
            np.abs(total_refund) / np.maximum(gross_purchase, 1.0),
            0.0,
        )
        out["deposit_to_spend_ratio"] = (np.maximum(deposit, 0.0) + 1.0) / (np.maximum(net_spend, 0.0) + 1.0)
        out["balance_to_salary_ratio"] = balance / np.maximum(salary, 1.0)
        out["balance_per_product"] = balance / np.maximum(products, 1.0)
        out["log_recency"] = np.log1p(np.maximum(out["recency_days"], 0.0))
        out["log_net_spending"] = np.log1p(np.maximum(net_spend, 0.0))
        out["log_balance"] = np.log1p(np.maximum(balance, 0.0))

        # 4. Digital engagement & support friction
        failed_logins = out["failed_logins_12m"]
        tickets = out["ticket_count_12m"]
        out["digital_tx_share"] = out["mobile_app_tx_share"] + out["internet_banking_tx_share"]
        out["failed_login_rate"] = np.where(
            (app_12m + failed_logins) > 0,
            failed_logins / np.maximum(app_12m + failed_logins, 1.0),
            0.0,
        )
        out["ticket_escalation_rate"] = np.where(
            tickets > 0,
            out["open_or_escalated_tickets_12m"] / np.maximum(tickets, 1.0),
            0.0,
        )
        out["tickets_per_month"] = tickets / elig_m

        # 5. Structural-null indicators & non-linear banking risk interactions
        age = out["age"]
        active = out["active_member"]
        out["is_zero_balance"] = (balance == 0.0).astype(np.float64)
        out["has_mobile_session"] = out["avg_session_duration_sec_mean"].notna().astype(np.float64)
        out["has_closed_ticket"] = out["avg_resolution_hours"].notna().astype(np.float64)
        out["is_web_only"] = (out["device_os"] == "Web Only").astype(np.float64)
        out["is_single_product"] = (products == 1.0).astype(np.float64)
        out["is_high_product_risk"] = (products >= 3.0).astype(np.float64)
        out["age_midlife_distance"] = np.abs(age - 55.0)
        out["is_inactive_older"] = ((active == 0.0) & (age >= 45.0)).astype(np.float64)
        out["age_x_products"] = age * products
        out["age_x_inactive"] = age * (1.0 - active)
        out["tenure_to_age_ratio"] = out["tenure"] / np.maximum(age, 1.0)

        # Replace any inf/-inf created by unexpected extreme inference inputs with NaN
        num_all = [c for c in out.columns if c not in CATEGORICAL_FEATURES]
        out[num_all] = out[num_all].replace([np.inf, -np.inf], np.nan)
        return out


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Selects a fixed subset of columns inside an sklearn Pipeline."""

    def __init__(self, columns: list[str] | None = None) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ColumnSelector":
        _ = y
        if self.columns is None:
            self.selected_columns_ = list(X.columns)
        else:
            missing = [c for c in self.columns if c not in X.columns]
            if missing:
                raise ValueError(f"ColumnSelector missing expected columns: {missing}")
            self.selected_columns_ = list(self.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.selected_columns_].copy()


def build_preprocessor(feature_names: list[str], scale_numeric: bool = True) -> ColumnTransformer:
    """Create a ColumnTransformer for imputation, optional scaling, and one-hot encoding."""
    cat_cols = [c for c in feature_names if c in CATEGORICAL_FEATURES]
    num_cols = [c for c in feature_names if c not in CATEGORICAL_FEATURES]

    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(("num", Pipeline(num_steps), num_cols))
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
