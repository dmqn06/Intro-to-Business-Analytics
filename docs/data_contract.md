# Team Data Contract — Digital Bank Customer Churn & Segmentation

**Schema Version:** `v1.0-clean` (Phase 2 — Handoff 2 / Checkpoint 1 Ready for Modules 2–7)  
**Owner:** Data Engineer (Git Branch: `de/data-pipeline`)  
**Aligned With:** `docs/TEAM_CONTRACT.md`, `docs/GIT_WORKFLOW.md`, `models/model_manifest.template.json`  
**Python Environment:** Python `3.12`, `random_state = 42`

---

## 1. Purpose & Governance

This Data Contract establishes the exact schemas, grains, keys, allowed values, structural-null rules, sign conventions, temporal boundaries, and handoff guarantees between the **Data Engineer** and downstream consumers (**Data Analyst**, **ML Engineer — Classification**, **ML Engineer — Segmentation**, and **MLOps Lead**).

### Change Control Policy
- Any breaking schema modification (column rename, data type change, allowed-value change, or grain change) requires bumping the schema version (`v1.x`), notifying all 4 teammates before merge, and updating `docs/data_contract.md`, `docs/data_dictionary.md`, and `docs/data_dictionary.xlsx` in the same commit.
- `data/raw/Bank Customer Churn Prediction.csv` is strictly read-only and never modified or relocated.
- **Blind-Cleaning & Isolation Rule:** No downstream EDA, feature engineering, clustering, or classification code may ever read `data/synthetic/pristine/` or `data/synthetic/logs/corruption_log.csv` (both are gitignored and strictly reserved for Phase 2 cleaning benchmark evaluation).

---

## 2. Two-Stage Handoff Protocol

| Handoff | Module / Milestone | Files Delivered | Primary Audience | Guarantees & Scope |
| :--- | :--- | :--- | :--- | :--- |
| **Handoff 1 (`v1.0-raw`)** | End of Phase 1 (Module 1 → Module 2, branch `de/data-pipeline`) | `data/raw/Bank Customer Churn Prediction.csv`, `data/synthetic/raw/*`, `docs/data_contract.md`, `docs/data_dictionary.md`, `docs/data_dictionary.xlsx`, `docs/data_quality_known_issues.md` | Data Analyst (EDA) & ML Engineers (schema review) | Realistic raw synthetic feeds with documented system-level quality issues for genuine EDA discovery. Row-level `corruption_log.csv` and `pristine/` are withheld. |
| **Handoff 2 (`v1.0-clean`)** | End of Phase 2 (Module 3 → Checkpoint 1 PR to `main`) | `data/processed/*` (5 normalized tables + 1-row/customer `bank_churn_clean.parquet`), `data/synthetic/quarantine/*`, `docs/cleaning_report.md`, updated `docs/data_contract.md` & `docs/data_dictionary.*` | ML-Classification, ML-Segmentation, MLOps Lead, Data Analyst | 100% schema-, referential-, and temporal-validated. **No encoding, scaling, or SMOTE applied** (reserved for Module 4 post-split). |

---

## 3. Dataset Inventory, Grain & Keys

| Dataset | Layer & File Path | Grain | Primary Key | Foreign Key(s) | Storage | Consumers |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `customers` | `data/raw/Bank Customer Churn Prediction.csv` (Phase 2: `data/processed/customers.parquet`) | 1 row / customer | `customer_id` | — | CSV / Parquet | All 5 members |
| `customer_metadata` | Phase 1: `data/synthetic/raw/customer_metadata_raw.csv` (Phase 2: `data/processed/customer_metadata.parquet`) | 1 row / customer | `customer_id` | `customer_id` → `customers` | CSV / Parquet | DA, ML, MLOps |
| `transactions` | Phase 1: `data/synthetic/raw/transactions_raw.parquet` (Phase 2: `data/processed/transactions.parquet`) | 1 row / transaction | `transaction_id` | `customer_id` → `customers`; `related_transaction_id` → `transactions.transaction_id` | **Parquet** | DA, ML |
| `monthly_app_usage` | Phase 1: `data/synthetic/raw/monthly_app_usage_raw.parquet` (Phase 2: `data/processed/monthly_app_usage.parquet`) | **1 row / customer / eligible month** | `(customer_id, month)` | `customer_id` → `customers` | Parquet | DA, ML |
| `support_tickets` | Phase 1: `data/synthetic/raw/support_tickets_raw.csv` (Phase 2: `data/processed/support_tickets.parquet`) | 1 row / ticket | `ticket_id` | `customer_id` → `customers` | CSV / Parquet | DA, ML |
| `bank_churn_clean` *(Phase 2 Clean View)* | `data/processed/bank_churn_clean.parquet` (+ `.csv`) | 1 row / customer (`10,000` rows × `37` cols) | `customer_id` | 1-to-1 with `customers` | Parquet + CSV | ML-Class, ML-Seg, MLOps (`model_manifest.json`) |

---

## 4. Temporal Boundaries & Methodological Assumptions

- **Observation Window:** `2025-01-01` to `2025-12-31` (`as_of_date = 2025-12-31 23:59:59`).
- **Hypothetical Prediction Horizon:** `Q1 2026` (`2026-01-01` to `2026-03-31`).
- **Exact `account_open_date` Range:** `2015-01-01` to `2025-11-30`.
  - For `tenure` in `{1..10}`: calendar year `2025 - tenure` (`[YYYY-01-01, YYYY-12-31]`).
  - For `tenure == 0` (`413` customers): `[2025-01-01, 2025-11-30]`. Every `tenure == 0` customer has **at least one full observable calendar month (`2025-12`) plus a partial opening eligible calendar month** (e.g., opening `2025-11-30` yields 1 day in `2025-11` and 31 days in `2025-12`).
- **Currency Assumption:** **EUR (€)** is an explicit assumption applied **solely to synthetic financial data** (`transactions.transaction_amount`). Original Kaggle monetary fields (`balance`, `estimated_salary`) are preserved untouched as currency-aligned numeric values.
- **Backward-Conditioned Simulation Limitation:** Because the original Kaggle CSV has a static `churn` column with no verified churn timestamp or snapshot date, behavioral histories are probabilistically backward-conditioned under the hypothetical `Q1 2026` horizon. This dataset **must not** be claimed to represent verified future churn outcomes or real Q1 2026 customer activity.

---

## 5. Canonical Enums, Fallback Sentinels & Business Rules

### 5.1 Canonical Domain Values vs. Phase 2 Cleaning Fallback Sentinels

| Table.Column | Canonical Values (Pristine & Valid Raw) | Phase 2 Processed Cleaning Fallback Only |
| :--- | :--- | :--- |
| `customer_metadata.device_os` | `iOS`, `Android`, `Web Only` | `Unknown` |
| `transactions.transaction_type` | `purchase`, `transfer`, `bill_payment`, `atm_withdrawal`, `deposit`, `refund` | *(None — invalid types quarantined)* |
| `transactions.transaction_channel` | `Mobile App`, `Internet Banking`, `ATM`, `Branch` | `Unknown` *(never inferred from customer mode)* |
| `support_tickets.issue_category` | `App Technical Issue`, `Card & Payment`, `Fee Dispute`, `Transfer Delay`, `Account Access`, `General Inquiry` | `Unspecified` |
| `support_tickets.resolution_status` | `Resolved`, `Escalated`, `Open` | *(None)* |

### 5.2 Core Cross-Table Business Rules
1. **Channel vs. Digital Login Distinction:** `transactions.transaction_channel` records how a financial transaction was executed; `monthly_app_usage.app_login_count` measures **mobile application logins only** (excluding `Internet Banking` web logins).
2. **ATM Rule:** `transaction_type == 'atm_withdrawal'` strictly uses `transaction_channel == 'ATM'` (`100%`).
3. **`Web Only` Customers:** Prohibited from `Mobile App` (`0` Mobile App transactions, `app_login_count == 0`, `failed_login_count == 0`, `avg_session_duration_sec IS NULL`); online transactions use `Internet Banking`; `ATM` and `Branch` are fully permitted.
4. **`eligible month` Panel Guarantee:** `monthly_app_usage` emits one row per customer for every calendar month from `max('2025-01', account_open_month)` through `'2025-12'`, including dormant/zero-login months and all `Web Only` customers.
5. **Refund Referential & Cap Integrity:** Every `refund` has negative `transaction_amount`, non-null `related_transaction_id` referencing an earlier 2025 `purchase` of the same `customer_id`, `refund.transaction_timestamp > parent.transaction_timestamp`, and cumulative `sum(abs(refund.transaction_amount)) <= parent.transaction_amount`. In Phase 2, if a parent `purchase` is quarantined, dependent refund(s) are inspected and quarantined consistently.
6. **Structural Nulls (Legitimate — MUST Preserve):**
   - `transactions.related_transaction_id IS NULL` for all non-refund transaction types.
   - `monthly_app_usage.avg_session_duration_sec IS NULL` when `app_login_count == 0`.
   - `support_tickets.resolution_hours IS NULL` when `resolution_status == 'Open'`.
7. **Ambiguous Near-Duplicates (Phase 2 Policy):** Exact duplicates (identical `transaction_id` & row values) are removed automatically in Phase 2. Ambiguous near-duplicates are **not** auto-deleted; they are retained in `data/processed/transactions.parquet` with `is_suspected_duplicate = True` and copied to `data/synthetic/quarantine/ambiguous_near_duplicates.parquet`. In `data/processed/bank_churn_clean.parquet`, customer-level transaction aggregates exclude `is_suspected_duplicate == True` by default (documented for downstream transparency).

### 5.3 Transaction Sign Conventions & RFM Monetary Definitions

| `transaction_type` | Sign (`EUR`) | Cash-Flow Role | Included in Purchase Spending? |
| :--- | :--- | :--- | :--- |
| `purchase` | Positive (`> 0`) | Merchant spending outflow | Yes (`gross_purchase_amount`) |
| `refund` | Negative (`< 0`) | Purchase reimbursement | Yes (`total_refund_amount`, offsets `purchase`) |
| `bill_payment`, `transfer`, `atm_withdrawal` | Positive (`> 0`) | Non-purchase outflows / cash movement | Tracked separately |
| `deposit` | Positive (`> 0`) | **Cash inflow (credit)** | **No — MUST NOT be counted as spending** |

Standard RFM Monetary formulas agreed across DA and ML Engineers:
- `gross_purchase_amount` = sum of `transaction_amount` where `transaction_type == 'purchase'`
- `total_refund_amount` = sum of `transaction_amount` where `transaction_type == 'refund'` (negative EUR)
- `net_spending` = `gross_purchase_amount + total_refund_amount` (guaranteed `>= 0`)
- `total_deposit_inflow` = sum of `transaction_amount` where `transaction_type == 'deposit'`
