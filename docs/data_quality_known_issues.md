# Data Quality Known-Issues Overview (System-Level Guide for Module 2 EDA)

**Handoff Stage:** Phase 1 → Handoff 1 (`v1.0-raw`)  
**Audience:** Data Analyst (Module 2 — Exploratory Data Analysis) & ML Engineers  
**Author:** Data Engineer (`de/data-pipeline`)

---

## 1. Purpose of This Document

In a real digital bank, analytics tables are ingested from multiple independent operational systems (Core Banking Ledger, Payment Gateway, Mobile App Telemetry SDK, ATM Partner Network, and Legacy CRM). Because the original Kaggle dataset (`data/raw/Bank Customer Churn Prediction.csv`) is already clean (`0` missing values, `0` duplicates, `0` negative balances), the raw synthetic feeds in `data/synthetic/raw/` intentionally reflect **realistic multi-system ingestion imperfections** so that:

1. **Module 2 (EDA)** genuinely discovers, quantifies, and visualizes real data quality patterns before cleaning.
2. **Module 3 (Data Cleaning)** executes a meaningful, verifiable blind-cleaning pipeline with transparent Before/After comparisons.

> **Blind-Cleaning Governance Note:** This document describes known failure categories at the **operational system level only**. Row-level ground-truth keys (`data/synthetic/logs/corruption_log.csv`) and pristine benchmark copies (`data/synthetic/pristine/`) are intentionally withheld at Handoff 1 and reserved strictly for independent cleaning evaluation in Phase 2.

---

## 2. Base Kaggle Dataset Audit (`data/raw/Bank Customer Churn Prediction.csv`)

No synthetic errors were introduced into the Kaggle file. Baseline audit confirms:
- `10,000` unique customers × `12` columns; `0` missing values; `0` duplicate rows.
- `0` negative balances and `0` underage (`age < 18`) records.
- **Legitimate / notable patterns to preserve (not data errors):**
  - `balance == 0.00` occurs in `3,617` rows (`36.17%`) — valid dormant/zero-balance accounts carrying strong churn relevance.
  - `age` ranges from `18` to `92` (`12` customers `> 80`, `2` customers `> 90`) — valid elderly account holders.
  - `tenure == 0` occurs in `413` customers (`< 1` year with the bank; partial opening calendar month in 2025).
  - `estimated_salary` has `4` extreme low values `< 100` (minimum `11.58`) — worth highlighting in EDA, preserved rather than blindly deleted.

---

## 3. Operational System Failure Categories Present in `data/synthetic/raw/`

During Module 2 EDA, the Data Analyst should inspect and quantify the following real-world raw source failure patterns:

| # | Operational System | Affected Raw Table(s) | Nature of Issue to Investigate in EDA |
| :--- | :--- | :--- | :--- |
| 1 | **Payment Gateway / Batch Sync** | `transactions_raw.parquet` | Transient gateway timeouts and batch re-runs produce both **exact duplicate rows** (identical `transaction_id`) and **ambiguous payment-retry near-duplicates** (distinct `transaction_id`, identical customer/amount/type/channel within seconds). |
| 2 | **Partner Feeds & Legacy CRM Exports** | `transactions_raw.parquet`, `customer_metadata_raw.csv`, `support_tickets_raw.csv` | Unstandardized casing, leading/trailing whitespace, and legacy alias labels on `transaction_channel`, `device_os`, and `issue_category`. |
| 3 | **Mobile Telemetry SDK & Feed Outages** | `monthly_app_usage_raw.parquet`, `transactions_raw.parquet`, `support_tickets_raw.csv`, `customer_metadata_raw.csv` | Localized missing values (`NULL`) caused by an Android SDK telemetry bug, partner channel feed dropouts, and legacy CRM sync gaps. |
| 4 | **Core Ledger Sign-Flip & Counter Underflow Bugs** | `transactions_raw.parquet`, `monthly_app_usage_raw.parquet`, `support_tickets_raw.csv` | Invalid zero or negative `transaction_amount` on **non-refund** transaction types (some potentially affecting parent purchases linked to refunds), impossible negative `app_login_count`, and negative `resolution_hours` on closed tickets. |
| 5 | **Timezone / Clock-Skew Ingestion Batches** | `transactions_raw.parquet`, `support_tickets_raw.csv` | Small batches of timestamps falling outside the valid temporal boundaries (strictly before a customer's `account_open_date` or spilling past `2025-12-31` into `2026-01`). |

---

## 4. Legitimate Business Edge Cases (DO NOT Confuse With Data Errors)

When profiling `data/synthetic/raw/` during EDA, distinguish genuine banking domain rules from corrupted records:

1. **Valid Negative `transaction_amount` on `refund`:** Negative EUR values are **valid and expected** strictly when `transaction_type == 'refund'`, linked via `related_transaction_id` to an original `purchase`.
2. **Valid `deposit` Inflows:** Positive `transaction_amount` values with `transaction_type == 'deposit'` represent inflows and must **not** be summed into customer spending.
3. **Valid Structural Nulls:**
   - `transactions.related_transaction_id` is `NULL` for all non-refund transactions.
   - `monthly_app_usage.avg_session_duration_sec` is `NULL` whenever `app_login_count == 0` (including dormant months and all `Web Only` customers).
   - `support_tickets.resolution_hours` is `NULL` whenever `resolution_status == 'Open'`.
4. **Valid Partial Opening Months (`tenure == 0`):** Customers who opened accounts mid-2025 naturally have lower transaction and login volumes in their opening month (e.g., an account opened `2025-11-30` has only 1 active day in `2025-11`).
5. **Valid High-Value Statistical Tails:** Right-skewed Log-Normal transfers/deposits represent legitimate affluent customer activity and should not be automatically removed as outliers.

---

## 5. Requested Feedback From Data Analyst (Before Phase 2 Cleaning)

At the end of Module 2 EDA, please share with the Data Engineer:
1. Summary of all data quality anomalies discovered across `data/raw/` and `data/synthetic/raw/`.
2. Any edge cases, additional anomalies, or channel/refund/RFM nuances uncovered during visualization.
3. Confirmation of desired customer-level summary metrics for `data/processed/bank_churn_clean.parquet` (aligned with ML Engineers & MLOps).
