"""Configuration, paths, and canonical schema definitions for churn classification."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

CLEAN_DATA_PATH = REPO_ROOT / "data" / "processed" / "bank_churn_clean.parquet"
MODELS_DIR = REPO_ROOT / "models"
NOTEBOOKS_DIR = REPO_ROOT / "notebooks" / "03_classification"

MANIFEST_TEMPLATE_PATH = MODELS_DIR / "model_manifest.template.json"
MANIFEST_PATH = MODELS_DIR / "model_manifest.json"
CHURN_PIPELINE_PATH = MODELS_DIR / "churn_pipeline.joblib"
REFERENCE_DATA_PATH = MODELS_DIR / "reference_data.parquet"
EXPERIMENT_RESULTS_PATH = NOTEBOOKS_DIR / "experiment_results.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

ID_COL = "customer_id"
TARGET_COL = "churn"

# 10 base Kaggle input features (excluding customer_id and churn)
BASE_KAGGLE_FEATURES: list[str] = [
    "credit_score",
    "country",
    "gender",
    "age",
    "tenure",
    "balance",
    "products_number",
    "credit_card",
    "active_member",
    "estimated_salary",
]

# 25 synthetic & cleaned behavioral input features from bank_churn_clean.parquet
SYNTHETIC_FEATURES: list[str] = [
    "branch_region",
    "device_os",
    "eligible_months_2025",
    "recency_days",
    "tx_count_12m",
    "tx_count_q4",
    "tx_count_q1q3",
    "tx_monthly_avg",
    "gross_purchase_amount",
    "total_refund_amount",
    "net_spending",
    "refund_count_12m",
    "total_deposit_inflow",
    "mobile_app_tx_share",
    "internet_banking_tx_share",
    "atm_tx_share",
    "branch_tx_share",
    "app_logins_12m",
    "app_logins_q4",
    "app_logins_monthly_avg",
    "failed_logins_12m",
    "avg_session_duration_sec_mean",
    "ticket_count_12m",
    "open_or_escalated_tickets_12m",
    "avg_resolution_hours",
]

ALL_INPUT_FEATURES: list[str] = BASE_KAGGLE_FEATURES + SYNTHETIC_FEATURES

CATEGORICAL_FEATURES: list[str] = [
    "country",
    "gender",
    "branch_region",
    "device_os",
]

NUMERIC_INPUT_FEATURES: list[str] = [
    col for col in ALL_INPUT_FEATURES if col not in CATEGORICAL_FEATURES
]

# Columns with legitimate structural NULLs in data/processed/bank_churn_clean.parquet
STRUCTURAL_NULL_FEATURES: list[str] = [
    "avg_session_duration_sec_mean",
    "avg_resolution_hours",
]

# Integer-typed base/count features for manifest dtype reporting
INTEGER_FEATURES: set[str] = {
    "credit_score",
    "age",
    "tenure",
    "products_number",
    "credit_card",
    "active_member",
    "eligible_months_2025",
    "tx_count_12m",
    "tx_count_q4",
    "tx_count_q1q3",
    "refund_count_12m",
    "app_logins_12m",
    "app_logins_q4",
    "failed_logins_12m",
    "ticket_count_12m",
    "open_or_escalated_tickets_12m",
}

# Human-readable labels for models/model_manifest.json
FEATURE_LABELS: dict[str, str] = {
    "credit_score": "Credit Score",
    "country": "Country",
    "gender": "Gender",
    "age": "Age",
    "tenure": "Tenure (Years)",
    "balance": "Account Balance",
    "products_number": "Number of Products",
    "credit_card": "Has Credit Card",
    "active_member": "Active Member",
    "estimated_salary": "Estimated Salary",
    "branch_region": "Branch Region",
    "device_os": "Device OS",
    "eligible_months_2025": "Eligible Months (2025)",
    "recency_days": "Recency (Days Since Last Tx)",
    "tx_count_12m": "Transactions (12M)",
    "tx_count_q4": "Transactions (Q4)",
    "tx_count_q1q3": "Transactions (Q1-Q3)",
    "tx_monthly_avg": "Monthly Avg Transactions",
    "gross_purchase_amount": "Gross Purchase Amount (EUR)",
    "total_refund_amount": "Total Refund Amount (EUR)",
    "net_spending": "Net Spending (EUR)",
    "refund_count_12m": "Refund Count (12M)",
    "total_deposit_inflow": "Total Deposit Inflow (EUR)",
    "mobile_app_tx_share": "Mobile App Tx Share",
    "internet_banking_tx_share": "Internet Banking Tx Share",
    "atm_tx_share": "ATM Tx Share",
    "branch_tx_share": "Branch Tx Share",
    "app_logins_12m": "App Logins (12M)",
    "app_logins_q4": "App Logins (Q4)",
    "app_logins_monthly_avg": "Monthly Avg App Logins",
    "failed_logins_12m": "Failed App Logins (12M)",
    "avg_session_duration_sec_mean": "Avg Session Duration (sec)",
    "ticket_count_12m": "Support Tickets (12M)",
    "open_or_escalated_tickets_12m": "Open/Escalated Tickets (12M)",
    "avg_resolution_hours": "Avg Ticket Resolution Hours",
}
