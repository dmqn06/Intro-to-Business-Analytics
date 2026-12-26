"""Generates synchronized English Data Dictionary deliverables:
  - docs/data_dictionary.md
  - docs/data_dictionary.xlsx

Covers all 5 relational tables (Kaggle base + 4 synthetic tables) plus the planned
Phase 2 customer-level clean view (bank_churn_clean), with full 10-column field
specifications, canonical values vs. processed fallback sentinels, sign conventions,
structural-null catalog, and backward-conditioned simulation limitations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src.data_engineering.config_loader import load_config


FIELD_SPECS: list[dict[str, str]] = [
    # --- Table 1: customers (Kaggle Base) ---
    {
        "table": "customers",
        "column": "customer_id",
        "source": "Kaggle Base",
        "dtype": "int64",
        "nullable": "No",
        "unit": "ID",
        "canonical": "10,000 unique IDs (15565701–15815690)",
        "fallback": "—",
        "range": "Unique positive 8-digit integer",
        "logic": "Original primary key from Kaggle 'Bank Customer Churn Prediction' dataset; untouched global join key across all tables.",
    },
    {
        "table": "customers",
        "column": "credit_score",
        "source": "Kaggle Base",
        "dtype": "int64",
        "nullable": "No",
        "unit": "Score",
        "canonical": "Continuous integer score",
        "fallback": "—",
        "range": "[350, 850]",
        "logic": "Original Kaggle customer credit score reflecting creditworthiness; unmodified.",
    },
    {
        "table": "customers",
        "column": "country",
        "source": "Kaggle Base",
        "dtype": "string",
        "nullable": "No",
        "unit": "Country",
        "canonical": "France, Germany, Spain",
        "fallback": "—",
        "range": "3 Eurozone markets (5,014 / 2,509 / 2,477)",
        "logic": "Original customer country of residence; grounds Eurozone EUR assumption for synthetic monetary fields and regional mapping.",
    },
    {
        "table": "customers",
        "column": "gender",
        "source": "Kaggle Base",
        "dtype": "string",
        "nullable": "No",
        "unit": "Category",
        "canonical": "Male, Female",
        "fallback": "—",
        "range": "Male (5,457), Female (4,543)",
        "logic": "Original customer demographic gender attribute; unmodified.",
    },
    {
        "table": "customers",
        "column": "age",
        "source": "Kaggle Base",
        "dtype": "int64",
        "nullable": "No",
        "unit": "Years",
        "canonical": "Adult customer age",
        "fallback": "—",
        "range": "[18, 92]",
        "logic": "Original customer age (12 customers > 80, 2 > 90; 0 invalid < 18). Valid elderly accounts retained; conditions synthetic device_os and channel propensities.",
    },
    {
        "table": "customers",
        "column": "tenure",
        "source": "Kaggle Base",
        "dtype": "int64",
        "nullable": "No",
        "unit": "Years",
        "canonical": "Completed years with bank",
        "fallback": "—",
        "range": "[0, 10] (413 rows with tenure = 0)",
        "logic": "Original completed years with the bank; governs exact calendar-year account_open_date derivation and eligible observation months.",
    },
    {
        "table": "customers",
        "column": "balance",
        "source": "Kaggle Base",
        "dtype": "float64",
        "nullable": "No",
        "unit": "Numeric (EUR-aligned*)",
        "canonical": "Non-negative balance",
        "fallback": "—",
        "range": "[0.00, 250898.09] (36.17% are 0.00)",
        "logic": "Original Kaggle account balance (*Kaggle does not declare currency; treated as currency-aligned numeric). Zero balances are legitimate banking states and never dropped.",
    },
    {
        "table": "customers",
        "column": "products_number",
        "source": "Kaggle Base",
        "dtype": "int64",
        "nullable": "No",
        "unit": "Count",
        "canonical": "1, 2, 3, 4",
        "fallback": "—",
        "range": "[1, 4]",
        "logic": "Original number of active bank products held; scales synthetic transaction frequency and support-ticket arrival rate.",
    },
    {
        "table": "customers",
        "column": "credit_card",
        "source": "Kaggle Base",
        "dtype": "int64",
        "nullable": "No",
        "unit": "Binary Flag",
        "canonical": "0, 1",
        "fallback": "—",
        "range": "{0, 1} (70.55% = 1)",
        "logic": "Original indicator of credit card ownership; mildly elevates synthetic purchase volume and Card & Payment ticket share.",
    },
    {
        "table": "customers",
        "column": "active_member",
        "source": "Kaggle Base",
        "dtype": "int64",
        "nullable": "No",
        "unit": "Binary Flag",
        "canonical": "0, 1",
        "fallback": "—",
        "range": "{0, 1} (51.51% = 1)",
        "logic": "Original bank-defined active status; conditions synthetic monthly dormancy probability, transaction frequency, and mobile app logins.",
    },
    {
        "table": "customers",
        "column": "estimated_salary",
        "source": "Kaggle Base",
        "dtype": "float64",
        "nullable": "No",
        "unit": "Numeric (EUR-aligned*)",
        "canonical": "Positive numeric estimate",
        "fallback": "—",
        "range": "[11.58, 199992.48] (4 rows < 100)",
        "logic": "Original estimated annual salary (*Kaggle does not declare currency). Extreme low values (< 100) are preserved and documented rather than deleted; softly scales synthetic transaction amounts.",
    },
    {
        "table": "customers",
        "column": "churn",
        "source": "Kaggle Base",
        "dtype": "int64",
        "nullable": "No",
        "unit": "Binary Target",
        "canonical": "0 (Stayed), 1 (Churned)",
        "fallback": "—",
        "range": "{0, 1} (20.37% churn)",
        "logic": "Existing static Kaggle target label assumed to map to hypothetical Q1 2026 prediction horizon (not a verified Q1 2026 outcome; see Limitations).",
    },
    # --- Table 2: customer_metadata (Synthetic) ---
    {
        "table": "customer_metadata",
        "column": "customer_id",
        "source": "Synthetic",
        "dtype": "int64",
        "nullable": "No",
        "unit": "ID",
        "canonical": "Exact 1-to-1 match with customers",
        "fallback": "—",
        "range": "10,000 unique IDs (PK & FK)",
        "logic": "1-to-1 foreign key linking extended account metadata to customers without modifying the raw Kaggle CSV.",
    },
    {
        "table": "customer_metadata",
        "column": "account_open_date",
        "source": "Synthetic",
        "dtype": "datetime64[ns] (date)",
        "nullable": "No",
        "unit": "ISO Date (YYYY-MM-DD)",
        "canonical": "Calendar date consistent with tenure",
        "fallback": "—",
        "range": "[2015-01-01, 2025-11-30]",
        "logic": "Generated via Faker (seed=42) using exact calendar years: tenure in 1..10 -> uniform in [date(2025-tenure,1,1), date(2025-tenure,12,31)]; tenure=0 -> uniform in [2025-01-01, 2025-11-30] (Dec 2025 truncated so each new customer has a partial opening month plus full Dec 2025).",
    },
    {
        "table": "customer_metadata",
        "column": "branch_region",
        "source": "Synthetic",
        "dtype": "string",
        "nullable": "No",
        "unit": "Region",
        "canonical": "5 authentic regions per country (France, Germany, Spain)",
        "fallback": "—",
        "range": "15 canonical European regions mapped strictly to customers.country",
        "logic": "Population-weighted categorical draw strictly conditioned on customers.country (e.g., Ile-de-France for France, Bavaria/NRW for Germany, Madrid/Catalonia for Spain).",
    },
    {
        "table": "customer_metadata",
        "column": "device_os",
        "source": "Synthetic",
        "dtype": "string",
        "nullable": "No (Processed)",
        "unit": "Category",
        "canonical": "iOS, Android, Web Only",
        "fallback": "Unknown",
        "range": "3 canonical platforms (+ Unknown cleaning fallback in processed)",
        "logic": "Multinomial draw conditioned on age and active_member (younger cohorts skew heavily toward Android/iOS; older cohorts have higher Web Only share). Web Only customers cannot use Mobile App but may use Internet Banking, ATM, and Branch.",
    },
    # --- Table 3: transactions (Synthetic) ---
    {
        "table": "transactions",
        "column": "transaction_id",
        "source": "Synthetic",
        "dtype": "string",
        "nullable": "No",
        "unit": "ID",
        "canonical": "Pattern ^TXN-[0-9]{8}$",
        "fallback": "—",
        "range": "Unique sequential ID per transaction",
        "logic": "Unique ledger primary key assigned to each base transaction and each linked refund record.",
    },
    {
        "table": "transactions",
        "column": "customer_id",
        "source": "Synthetic",
        "dtype": "int64",
        "nullable": "No",
        "unit": "ID",
        "canonical": "Valid FK in customers.customer_id",
        "fallback": "—",
        "range": "15565701–15815690",
        "logic": "Foreign key linking each ledger event to its account holder.",
    },
    {
        "table": "transactions",
        "column": "transaction_timestamp",
        "source": "Synthetic",
        "dtype": "datetime64[ns]",
        "nullable": "No",
        "unit": "Timestamp (YYYY-MM-DD HH:MM:SS)",
        "canonical": "Within customer's 2025 eligible window",
        "fallback": "—",
        "range": "[max(2025-01-01 00:00:00, account_open_date), 2025-12-31 23:59:59]",
        "logic": "Monthly frequency via Negative Binomial (active_member, products, credit_card, individual Log-Normal heterogeneity, European seasonality, Markov dormancy, and overlapping probabilistic late-2025 drift). Intraday hour conditioned on channel (Branch 09-16h; ATM 07-22h; digital 24h weighted).",
    },
    {
        "table": "transactions",
        "column": "transaction_amount",
        "source": "Synthetic",
        "dtype": "float64",
        "nullable": "No",
        "unit": "EUR (synthetic assumption)",
        "canonical": "Positive EUR for non-refunds; Negative EUR strictly for refund",
        "fallback": "—",
        "range": "Non-refund: [0.50, 50000.00]; Refund: [-50000.00, -0.50]",
        "logic": "Type-specific Log-Normal distribution softly scaled by estimated_salary, balance, and customer spend random effect (ATM withdrawals snapped to EUR 10 increments, [10, 2000]). Refunds are negative EUR (-100% full or partial fractions) capped so cumulative abs(refunds) <= parent purchase amount. Deposit is positive inflow and excluded from spending.",
    },
    {
        "table": "transactions",
        "column": "transaction_type",
        "source": "Synthetic",
        "dtype": "string",
        "nullable": "No",
        "unit": "Category",
        "canonical": "purchase, transfer, bill_payment, atm_withdrawal, deposit, refund",
        "fallback": "—",
        "range": "6 canonical banking transaction types",
        "logic": "Sampled conditionally on transaction_channel (atm_withdrawal occurs exclusively on ATM; deposit on Branch/ATM; purchase/bill_payment/transfer mainly digital/Branch). ~3.0% of eligible purchases trigger 1 or 2 linked refund rows.",
    },
    {
        "table": "transactions",
        "column": "transaction_channel",
        "source": "Synthetic",
        "dtype": "string",
        "nullable": "No (Processed)",
        "unit": "Category",
        "canonical": "Mobile App, Internet Banking, ATM, Branch",
        "fallback": "Unknown",
        "range": "4 canonical channels (+ Unknown cleaning fallback in processed)",
        "logic": "Customer-specific Dirichlet preference weights conditioned on device_os and age. Web Only has 0% Mobile App weight (uses Internet Banking, ATM, Branch). Distinct from app_login_count. Phase 2 infers ATM deterministically only for atm_withdrawal; never uses customer modal channel.",
    },
    {
        "table": "transactions",
        "column": "related_transaction_id",
        "source": "Synthetic",
        "dtype": "string",
        "nullable": "Yes (Structural)",
        "unit": "ID (Self-FK)",
        "canonical": "Parent purchase transaction_id for refund; NULL for all other types",
        "fallback": "—",
        "range": "Valid purchase transaction_id of same customer (if refund) else NULL",
        "logic": "Self-referencing foreign key linking every refund to its original 2025 purchase with refund_timestamp > parent_timestamp and cumulative abs(refunds) <= parent_amount. Structural NULL for non-refunds. Phase 2 cascades quarantine if parent purchase is invalidated.",
    },
    {
        "table": "transactions",
        "column": "is_suspected_duplicate",
        "source": "Derived QA Flag (Phase 2 Processed Only)",
        "dtype": "bool",
        "nullable": "No (Processed)",
        "unit": "Boolean",
        "canonical": "Absent in pristine & raw",
        "fallback": "False (default), True (ambiguous near-duplicate)",
        "range": "{False, True}",
        "logic": "Added exclusively in Phase 2 data/processed/transactions.parquet. Flags ambiguous near-duplicates (distinct transaction_id, matching customer/amount/type/channel within <= 10s) without auto-deleting them; flagged copies also exported to data/synthetic/quarantine/.",
    },
    # --- Table 4: monthly_app_usage (Synthetic) ---
    {
        "table": "monthly_app_usage",
        "column": "customer_id",
        "source": "Synthetic",
        "dtype": "int64",
        "nullable": "No",
        "unit": "ID",
        "canonical": "Valid FK in customers.customer_id",
        "fallback": "—",
        "range": "Composite PK (1/2) & FK",
        "logic": "Links monthly mobile app engagement records to each customer.",
    },
    {
        "table": "monthly_app_usage",
        "column": "month",
        "source": "Synthetic",
        "dtype": "string",
        "nullable": "No",
        "unit": "Calendar Month (YYYY-MM)",
        "canonical": "2025-01 through 2025-12",
        "fallback": "—",
        "range": "Every eligible open month >= max(2025-01, account_open_month)",
        "logic": "Composite PK (2/2). Emits one row per eligible calendar month for all 10,000 customers, including zero-login/dormant months and all Web Only customers. Opening month for tenure=0 may be partial.",
    },
    {
        "table": "monthly_app_usage",
        "column": "app_login_count",
        "source": "Synthetic",
        "dtype": "int64",
        "nullable": "No (Processed)",
        "unit": "mobile app logins/month",
        "canonical": "Non-negative integer",
        "fallback": "— (integer-safe imputation in Phase 2)",
        "range": "[0, 200]",
        "logic": "Measures mobile application logins ONLY (excludes Internet Banking web logins). Strictly 0 for Web Only. For iOS/Android: Mobile App tx count + Negative Binomial non-transactional logins (scaled by exposure, dormancy, and overlapping late-2025 drift). Phase 2 imputation guarantees int64 >= 0.",
    },
    {
        "table": "monthly_app_usage",
        "column": "failed_login_count",
        "source": "Synthetic",
        "dtype": "int64",
        "nullable": "No",
        "unit": "failed mobile logins/month",
        "canonical": "Non-negative integer",
        "fallback": "—",
        "range": "[0, 30]",
        "logic": "Strictly 0 for Web Only. For iOS/Android: zero-inflated Poisson capturing digital authentication friction, elevated modestly during disengagement/false-alarm periods.",
    },
    {
        "table": "monthly_app_usage",
        "column": "avg_session_duration_sec",
        "source": "Synthetic",
        "dtype": "float64",
        "nullable": "Yes (Structural)",
        "unit": "seconds/session",
        "canonical": "Positive float when app_login_count > 0; NULL when app_login_count == 0",
        "fallback": "— (structural NULL preserved)",
        "range": "[15.0, 3600.0] or structural NULL",
        "logic": "Gamma(shape=3.2, scale=60.0) clipped to [15, 3600] when app_login_count > 0. Strictly structural NULL whenever app_login_count == 0 (dormant months and Web Only customers).",
    },
    # --- Table 5: support_tickets (Synthetic) ---
    {
        "table": "support_tickets",
        "column": "ticket_id",
        "source": "Synthetic",
        "dtype": "string",
        "nullable": "No",
        "unit": "ID",
        "canonical": "Pattern ^TKT-[0-9]{6}$",
        "fallback": "—",
        "range": "Unique sequential ticket ID",
        "logic": "Primary key for customer support ticket records, ordered chronologically.",
    },
    {
        "table": "support_tickets",
        "column": "customer_id",
        "source": "Synthetic",
        "dtype": "int64",
        "nullable": "No",
        "unit": "ID",
        "canonical": "Valid FK in customers.customer_id",
        "fallback": "—",
        "range": "15565701–15815690",
        "logic": "Foreign key linking each service complaint ticket to the customer.",
    },
    {
        "table": "support_tickets",
        "column": "ticket_date",
        "source": "Synthetic",
        "dtype": "datetime64[ns] (date)",
        "nullable": "No",
        "unit": "ISO Date (YYYY-MM-DD)",
        "canonical": "Within customer's 2025 eligible window",
        "fallback": "—",
        "range": "[max(2025-01-01, account_open_date), 2025-12-31]",
        "logic": "Monthly Poisson arrival rate (~0.048/month base, scaled by exposure, failed_login_count, products_number >= 3, and overlapping late-2025 drift).",
    },
    {
        "table": "support_tickets",
        "column": "issue_category",
        "source": "Synthetic",
        "dtype": "string",
        "nullable": "No (Processed)",
        "unit": "Category",
        "canonical": "App Technical Issue, Card & Payment, Fee Dispute, Transfer Delay, Account Access, General Inquiry",
        "fallback": "Unspecified",
        "range": "6 canonical CRM categories (+ Unspecified cleaning fallback in processed)",
        "logic": "Multinomial conditioned on device_os (minimal App Technical Issue for Web Only), credit_card ownership, and failed_login_count.",
    },
    {
        "table": "support_tickets",
        "column": "resolution_status",
        "source": "Synthetic",
        "dtype": "string",
        "nullable": "No",
        "unit": "Category",
        "canonical": "Resolved, Escalated, Open",
        "fallback": "—",
        "range": "3 ticket resolution states at as_of_date (2025-12-31)",
        "logic": "Time-dependent status probabilities: earlier tickets are mostly Resolved/Escalated; tickets opened in late December (2025-12-18 to 2025-12-31) have higher probability of still being Open at cutoff.",
    },
    {
        "table": "support_tickets",
        "column": "resolution_hours",
        "source": "Synthetic",
        "dtype": "float64",
        "nullable": "Yes (Structural)",
        "unit": "Hours",
        "canonical": "Positive float when Resolved/Escalated; NULL when Open",
        "fallback": "— (structural NULL preserved)",
        "range": "[0.5, 720.0] or structural NULL",
        "logic": "Log-Normal draw (shorter median for Resolved, longer for Escalated). Strictly structural NULL whenever resolution_status == 'Open'.",
    },
    # --- Phase 2 Customer-Level Clean View: bank_churn_clean (10,000 rows x 37 cols) ---
    {
        "table": "bank_churn_clean",
        "column": "customer_id .. churn (12 base cols)",
        "source": "Kaggle Base (via Clean View)",
        "dtype": "Same as customers",
        "nullable": "No",
        "unit": "Same as customers",
        "canonical": "Untouched 12 Kaggle columns",
        "fallback": "—",
        "range": "10,000 unique customers",
        "logic": "1-to-1 unmodified Kaggle profile columns carried into the customer-level clean table for direct ML/MLOps consumption (zero encoding/scaling/SMOTE).",
    },
    {
        "table": "bank_churn_clean",
        "column": "branch_region, device_os",
        "source": "Derived Clean View",
        "dtype": "string",
        "nullable": "No",
        "unit": "Category",
        "canonical": "15 European regions; iOS / Android / Web Only",
        "fallback": "Unknown (device_os)",
        "range": "Non-null cleaned metadata",
        "logic": "Joined 1-to-1 from cleaned customer_metadata.parquet.",
    },
    {
        "table": "bank_churn_clean",
        "column": "eligible_months_2025",
        "source": "Derived Clean View",
        "dtype": "int64",
        "nullable": "No",
        "unit": "months",
        "canonical": "Count of customer eligible months in 2025",
        "fallback": "—",
        "range": "[2, 12]",
        "logic": "Count of eligible open calendar months in monthly_app_usage.parquet (12 for tenure >= 1; 2..12 for tenure = 0).",
    },
    {
        "table": "bank_churn_clean",
        "column": "recency_days",
        "source": "Derived Clean View",
        "dtype": "float64",
        "nullable": "No",
        "unit": "days",
        "canonical": "Days since last non-refund transaction",
        "fallback": "365.0 if 0 transactions",
        "range": "[0.0, 365.0]",
        "logic": "RFM Recency: (2025-12-31 23:59:59 - max non-refund transaction_timestamp) in days, computed on cleaned transactions with is_suspected_duplicate == False.",
    },
    {
        "table": "bank_churn_clean",
        "column": "tx_count_12m, tx_count_q4, tx_count_q1q3, tx_monthly_avg",
        "source": "Derived Clean View",
        "dtype": "int64 / float64",
        "nullable": "No",
        "unit": "transactions",
        "canonical": "Non-refund transaction counts & monthly average",
        "fallback": "0 / 0.0 if no transactions",
        "range": ">= 0",
        "logic": "RFM Frequency & trend building blocks from cleaned non-refund transactions (is_suspected_duplicate == False); tx_monthly_avg = tx_count_12m / eligible_months_2025.",
    },
    {
        "table": "bank_churn_clean",
        "column": "gross_purchase_amount, total_refund_amount, net_spending, refund_count_12m",
        "source": "Derived Clean View",
        "dtype": "float64 / int64",
        "nullable": "No",
        "unit": "EUR / count",
        "canonical": "Purchase spend (>=0), refunds (<=0), net spend (>=0)",
        "fallback": "0.0 / 0",
        "range": "net_spending = gross_purchase_amount + total_refund_amount >= 0",
        "logic": "Standardized RFM Monetary decomposition from cleaned transactions (is_suspected_duplicate == False), strictly excluding deposit inflows.",
    },
    {
        "table": "bank_churn_clean",
        "column": "total_deposit_inflow",
        "source": "Derived Clean View",
        "dtype": "float64",
        "nullable": "No",
        "unit": "EUR",
        "canonical": "Sum of deposit transactions (>= 0)",
        "fallback": "0.0",
        "range": ">= 0.0",
        "logic": "Cash inflows from transaction_type == 'deposit' (is_suspected_duplicate == False), tracked independently from spending.",
    },
    {
        "table": "bank_churn_clean",
        "column": "mobile_app_tx_share, internet_banking_tx_share, atm_tx_share, branch_tx_share",
        "source": "Derived Clean View",
        "dtype": "float64",
        "nullable": "No",
        "unit": "proportion (0–1)",
        "canonical": "Share of non-refund transactions per canonical channel",
        "fallback": "0.0 if 0 transactions",
        "range": "[0.0, 1.0]",
        "logic": "Behavioral channel mix computed on cleaned non-refund transactions (note: residual share if sum < 1.0 represents unrecoverable 'Unknown' raw channel rows).",
    },
    {
        "table": "bank_churn_clean",
        "column": "app_logins_12m, app_logins_q4, app_logins_monthly_avg, failed_logins_12m, avg_session_duration_sec_mean",
        "source": "Derived Clean View",
        "dtype": "int64 / float64",
        "nullable": "Yes (Structural on avg_session_duration_sec_mean)",
        "unit": "logins / seconds",
        "canonical": "Aggregated mobile app engagement metrics",
        "fallback": "0 for Web Only; structural NULL on duration when 0 logins all year",
        "range": "logins >= 0; duration in [15.0, 3600.0] or NULL",
        "logic": "Aggregated from cleaned monthly_app_usage.parquet (mobile app logins only; strictly 0 logins and NULL duration for Web Only customers).",
    },
    {
        "table": "bank_churn_clean",
        "column": "ticket_count_12m, open_or_escalated_tickets_12m, avg_resolution_hours",
        "source": "Derived Clean View",
        "dtype": "int64 / float64",
        "nullable": "Yes (Structural on avg_resolution_hours)",
        "unit": "tickets / hours",
        "canonical": "Aggregated support complaint friction metrics",
        "fallback": "0 tickets; structural NULL on avg_resolution_hours if 0 closed tickets",
        "range": "counts >= 0; hours in [0.5, 720.0] or NULL",
        "logic": "Aggregated from cleaned support_tickets.parquet preserving structural NULLs on Open tickets.",
    },
]


def build_markdown(cfg: dict[str, Any]) -> str:
    lines: list[str] = [
        "# English Data Dictionary — Digital Bank Customer Churn & Segmentation",
        "",
        f"**Schema Version:** `{cfg['schema_version']}`  ",
        "**Author:** Data Engineer (`de/data-pipeline`)  ",
        "**Observation Window:** `2025-01-01` to `2025-12-31` (`as_of_date = 2025-12-31 23:59:59`)  ",
        "**Hypothetical Prediction Horizon:** `Q1 2026` (`2026-01-01` to `2026-03-31`)  ",
        "**Synthetic Financial Currency Assumption:** `EUR (€)` (applied strictly to synthetic financial data; Kaggle monetary fields are treated as currency-aligned numeric values)  ",
        "",
        "---",
        "",
        "## 1. Global Assumptions & Mandatory Limitations",
        "",
        "1. **Backward-Conditioned Simulation Limitation:** The base Kaggle dataset (`data/raw/Bank Customer Churn Prediction.csv`) provides a static `churn` column without verified churn timestamps or historical snapshot dates. Assigning `2025-01-01`–`2025-12-31` as the observation window and `Q1 2026` as a **hypothetical prediction horizon**, while conditionally generating behavioral histories from the existing label with probabilistic overlap, constitutes **backward-conditioned simulation**. This dataset **must NOT** be claimed to represent verified future churn prediction or actual Q1 2026 customer behavior.",
        "2. **Exact Calendar-Year `account_open_date` & Partial Opening Months (`tenure = 0`):** For `tenure` in `{1..10}`, `account_open_date` falls uniformly in `[date(2025 - tenure, 1, 1), date(2025 - tenure, 12, 31)]`. For `tenure = 0` (`413` customers), `account_open_date` falls in `[2025-01-01, 2025-11-30]` (December 2025 openings are truncated so every customer has **at least one full observable calendar month (`2025-12`) plus a partial opening eligible calendar month**; e.g., opening `2025-11-30` yields `1` active day in `2025-11` and `31` days in `2025-12`).",
        "3. **Reproducibility & Layer Separation:** Generated with fixed `random_seed = 42`. Pristine data (`data/synthetic/pristine/`) and row-level `data/synthetic/logs/corruption_log.csv` are gitignored and reserved strictly for Phase 2 blind-cleaning evaluation.",
        "",
        "---",
        "",
        "## 2. Complete Field Specification Matrix (All 5 Tables + Planned Phase 2 View)",
        "",
        "| Table | Column Name | Source | Data Type | Nullable (Processed) | Unit | Canonical Values (Pristine) | Cleaning Fallback (Processed Only) | Valid Range / Constraints | Business Definition & Generation Logic / Assumption |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for row in FIELD_SPECS:
        lines.append(
            f"| `{row['table']}` | `{row['column']}` | {row['source']} | `{row['dtype']}` | {row['nullable']} | {row['unit']} | {row['canonical']} | {row['fallback']} | {row['range']} | {row['logic']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Entity Relationships, Grain & Structural-Null Catalog",
            "",
            "| Table | Grain | Primary Key | Foreign Key(s) | Structural Null Fields (Legitimate — Preserve) |",
            "| :--- | :--- | :--- | :--- | :--- |",
            "| `customers` | 1 row / customer (`10,000`) | `customer_id` | — | None |",
            "| `customer_metadata` | 1 row / customer (`10,000`) | `customer_id` | `customer_id` → `customers` | None |",
            "| `transactions` | 1 row / transaction (`~400k–550k`) | `transaction_id` | `customer_id` → `customers`; `related_transaction_id` → `transactions.transaction_id` | `related_transaction_id` is `NULL` for all non-refund types |",
            "| `monthly_app_usage` | 1 row / customer / **eligible month** (`~117.5k`) | `(customer_id, month)` | `customer_id` → `customers` | `avg_session_duration_sec` is `NULL` whenever `app_login_count == 0` (dormant months & `Web Only`) |",
            "| `support_tickets` | 1 row / ticket (`~6k–10k`) | `ticket_id` | `customer_id` → `customers` | `resolution_hours` is `NULL` whenever `resolution_status == 'Open'` |",
            "",
            "---",
            "",
            "## 4. Transaction Taxonomy, Sign Conventions & Channel Rules",
            "",
            "### 4.1 Transaction Types & RFM Monetary Accounting",
            "| `transaction_type` | Sign (`EUR`) | Cash-Flow Role | Included in Purchase Spending? |",
            "| :--- | :--- | :--- | :--- |",
            "| `purchase` | Positive (`> 0`) | Merchant spending outflow | Yes (`gross_purchase_amount`) |",
            "| `refund` | Negative (`< 0`) | Purchase reimbursement linked via `related_transaction_id` | Yes (`total_refund_amount`, offsets `purchase`) |",
            "| `bill_payment` | Positive (`> 0`) | Recurring utility/bill outflow | Tracked separately |",
            "| `transfer` | Positive (`> 0`) | Outgoing account/P2P transfer | Tracked separately |",
            "| `atm_withdrawal` | Positive (`> 0`) | Cash withdrawal (strictly `ATM` channel) | Tracked separately |",
            "| `deposit` | Positive (`> 0`) | **Cash inflow (credit)** | **No — MUST NOT be counted as spending** |",
            "",
            "- **RFM Monetary Formulas:** `gross_purchase_amount = sum(purchase)`, `total_refund_amount = sum(refund)` (negative EUR), `net_spending = gross_purchase_amount + total_refund_amount`, `total_deposit_inflow = sum(deposit)`.",
            "- **Refund Integrity:** Every refund references an existing 2025 `purchase` of the same customer (`refund_timestamp > parent_timestamp`), and cumulative `sum(abs(refund_amount)) <= parent_purchase_amount`.",
            "",
            "### 4.2 Channel Coherence & `Web Only` Permissions",
            "- **4 Canonical `transaction_channel` Values:** `Mobile App`, `Internet Banking`, `ATM`, `Branch` (processed fallback sentinel only: `Unknown`).",
            "- **Distinction From App Logins:** `transaction_channel` records how a financial transaction was performed; `monthly_app_usage.app_login_count` tracks **mobile application logins only**.",
            "- **`Web Only` Customers:** Prohibited from `Mobile App` (`0` Mobile App transactions; `app_login_count = 0`; `failed_login_count = 0`; structural `NULL` for `avg_session_duration_sec`). Online transactions use `Internet Banking`; `ATM` and `Branch` are explicitly permitted.",
            "- **6 Canonical `support_tickets.issue_category` Values:** `App Technical Issue`, `Card & Payment`, `Fee Dispute`, `Transfer Delay`, `Account Access`, `General Inquiry` (processed fallback sentinel only: `Unspecified`).",
            "",
            "---",
            "",
            "## 5. High-Level Raw Quality Categories & Changelog",
            "",
            "- **Raw Layer (`data/synthetic/raw/`):** Intentionally contains system-level banking ETL failure categories (gateway exact & near-duplicates, partner/CRM label drift, SDK/feed missing values, sign-flip/negative-counter bugs, clock-skew temporal violations) documented at a high level in `docs/data_quality_known_issues.md`. Row-level corruption logs remain restricted to Phase 2 evaluation.",
            "- **Changelog:**",
            "  - `v1.0-raw` (Phase 1 / Handoff 1): Initial complete English Data Dictionary synchronized with `Intro-to-Business-Analytics` repository layout (`de/data-pipeline`).",
            "  - `v1.0-clean` (Phase 2 / Handoff 2): Finalized processed schemas, documented blind-cleaning fallbacks (`Unknown`, `Unspecified`), `is_suspected_duplicate` QA flag, and complete 37-column `data/processed/bank_churn_clean.parquet` specification.",
            "",
        ]
    )
    return "\n".join(lines)


def build_excel(cfg: dict[str, Any], out_path: Path) -> None:
    wb = Workbook()

    header_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    sub_fill = PatternFill(start_color="EDF2F7", end_color="EDF2F7", fill_type="solid")
    header_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    bold_font = Font(name="Calibri", size=10, bold=True, color="1E293B")
    body_font = Font(name="Calibri", size=10, color="1E293B")
    thin_side = Side(style="thin", color="CBD5E1")
    border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    def style_sheet(ws, col_widths: list[int], freeze_cell: str = "A2") -> None:
        ws.freeze_panes = freeze_cell
        for idx, w in enumerate(col_widths, start=1):
            ws.column_dimensions[get_column_letter(idx)].width = w
        for r_idx, row in enumerate(ws.iter_rows(), start=1):
            for cell in row:
                cell.border = border
                if r_idx == 1:
                    cell.fill = header_fill
                    cell.font = header_font
                    cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
                else:
                    cell.font = body_font
                    cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)

    # Sheet 1: Overview & Assumptions
    ws1 = wb.active
    ws1.title = "Overview_Assumptions"
    ws1.append(["Attribute", "Specification / Policy"])
    overview_rows = [
        ("Project", "Customer Churn Prediction & Segmentation for a Digital Bank"),
        ("Schema Version", cfg["schema_version"]),
        ("Git Branch & Owner", "de/data-pipeline (Data Engineer)"),
        ("Random Seed", str(cfg["random_seed"])),
        ("Observation Window", "2025-01-01 to 2025-12-31 (as_of_date = 2025-12-31 23:59:59)"),
        ("Hypothetical Prediction Horizon", "Q1 2026 (2026-01-01 to 2026-03-31) — hypothetical, NOT verified future ground truth"),
        ("Currency Assumption", "EUR (€) applied strictly to synthetic financial fields (transactions.transaction_amount). Kaggle monetary columns are currency-aligned numeric units."),
        ("Tenure = 0 Opening Date Rule", "account_open_date in [2025-01-01, 2025-11-30] -> partial opening eligible month plus full December 2025."),
        ("Backward-Conditioned Simulation Limitation", "Static Kaggle churn label has no verified churn timestamp. Synthetic histories are probabilistically backward-conditioned with overlap; must not be claimed as real Q1 2026 behavior."),
        ("Pristine & Corruption Log Policy", "data/synthetic/pristine/ and data/synthetic/logs/corruption_log.csv are gitignored and restricted strictly to Phase 2 blind-cleaning evaluation."),
    ]
    for k, v in overview_rows:
        ws1.append([k, v])
    style_sheet(ws1, [34, 95])
    for r in range(2, ws1.max_row + 1):
        ws1.cell(r, 1).font = bold_font
        ws1.cell(r, 1).fill = sub_fill

    # Sheet 2: Field Specifications (Main Data Dictionary Matrix)
    ws2 = wb.create_sheet("Field_Specifications")
    ws2.append(
        [
            "Table Name",
            "Column Name",
            "Source",
            "Data Type",
            "Nullable (Processed)",
            "Unit",
            "Canonical Values (Pristine)",
            "Cleaning Fallback (Processed Only)",
            "Valid Range / Constraints",
            "Business Definition & Generation Logic / Assumption",
        ]
    )
    for row in FIELD_SPECS:
        ws2.append(
            [
                row["table"],
                row["column"],
                row["source"],
                row["dtype"],
                row["nullable"],
                row["unit"],
                row["canonical"],
                row["fallback"],
                row["range"],
                row["logic"],
            ]
        )
    style_sheet(ws2, [22, 26, 18, 18, 18, 22, 34, 24, 34, 62])
    for r in range(2, ws2.max_row + 1):
        ws2.cell(r, 1).font = bold_font
        ws2.cell(r, 2).font = bold_font

    # Sheet 3: Relationships & Structural Nulls
    ws3 = wb.create_sheet("Relationships_Grain")
    ws3.append(["Table Name", "Grain", "Primary Key", "Foreign Key(s)", "Structural Nulls (Legitimate)"])
    rel_rows = [
        ("customers", "1 row / customer (10,000)", "customer_id", "—", "None"),
        ("customer_metadata", "1 row / customer (10,000)", "customer_id", "customer_id -> customers.customer_id", "None"),
        ("transactions", "1 row / transaction (~400k-550k)", "transaction_id", "customer_id -> customers; related_transaction_id -> transactions.transaction_id", "related_transaction_id IS NULL for all non-refund types"),
        ("monthly_app_usage", "1 row / customer / eligible month (~117.5k)", "(customer_id, month)", "customer_id -> customers.customer_id", "avg_session_duration_sec IS NULL when app_login_count == 0 (dormant & Web Only)"),
        ("support_tickets", "1 row / ticket (~6k-10k)", "ticket_id", "customer_id -> customers.customer_id", "resolution_hours IS NULL when resolution_status == 'Open'"),
        ("bank_churn_clean", "1 row / customer (10,000 rows x 37 cols)", "customer_id", "1-to-1 with customers.customer_id", "avg_session_duration_sec_mean (when 0 logins all year), avg_resolution_hours (when 0 closed tickets)"),
    ]
    for r in rel_rows:
        ws3.append(list(r))
    style_sheet(ws3, [26, 30, 22, 46, 52])
    for r in range(2, ws3.max_row + 1):
        ws3.cell(r, 1).font = bold_font

    # Sheet 4: Transaction & Channel Rules
    ws4 = wb.create_sheet("Transaction_Sign_Rules")
    ws4.append(["transaction_type", "Sign Convention (EUR)", "Cash-Flow Role", "Included in Purchase Spending?", "Key Business Rules"])
    tx_rules = [
        ("purchase", "Positive (> 0)", "Merchant spending outflow", "Yes (gross_purchase_amount)", "Eligible parent for linked refunds via related_transaction_id."),
        ("refund", "Negative (< 0)", "Purchase reimbursement", "Yes (total_refund_amount; offsets purchase)", "Must link to earlier 2025 purchase of same customer; cumulative abs(refunds) <= parent amount."),
        ("bill_payment", "Positive (> 0)", "Recurring bill outflow", "No (tracked separately)", "Executed via Mobile App, Internet Banking, or Branch."),
        ("transfer", "Positive (> 0)", "Outgoing transfer", "No (tracked separately)", "Executed via Mobile App, Internet Banking, or Branch."),
        ("atm_withdrawal", "Positive (> 0)", "Cash withdrawal", "No (tracked separately)", "MUST use transaction_channel = 'ATM' (100% deterministic rule)."),
        ("deposit", "Positive (> 0)", "Cash inflow (credit)", "NO — MUST NOT be counted as spending", "Tracked separately as total_deposit_inflow; executed via Branch or ATM."),
    ]
    for r in tx_rules:
        ws4.append(list(r))
    style_sheet(ws4, [20, 22, 26, 34, 58])
    for r in range(2, ws4.max_row + 1):
        ws4.cell(r, 1).font = bold_font

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(out_path))


def run_build_data_dictionary(cfg: dict[str, Any] | None = None) -> tuple[Path, Path]:
    cfg = cfg or load_config()
    docs_dir = cfg["resolved_paths"]["docs_dir"]
    docs_dir.mkdir(parents=True, exist_ok=True)

    md_path = docs_dir / "data_dictionary.md"
    xlsx_path = docs_dir / "data_dictionary.xlsx"

    md_path.write_text(build_markdown(cfg), encoding="utf-8")
    build_excel(cfg, xlsx_path)
    return md_path, xlsx_path


if __name__ == "__main__":
    md_p, xl_p = run_build_data_dictionary()
    print(f"Generated: {md_p} and {xl_p}")
