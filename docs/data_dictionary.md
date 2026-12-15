# English Data Dictionary — Digital Bank Customer Churn & Segmentation

**Schema Version:** `v1.0-raw`  
**Author:** Data Engineer (`de/data-pipeline`)  
**Observation Window:** `2025-01-01` to `2025-12-31` (`as_of_date = 2025-12-31 23:59:59`)  
**Hypothetical Prediction Horizon:** `Q1 2026` (`2026-01-01` to `2026-03-31`)  
**Synthetic Financial Currency Assumption:** `EUR (€)` (applied strictly to synthetic financial data; Kaggle monetary fields are treated as currency-aligned numeric values)  

---

## 1. Global Assumptions & Mandatory Limitations

1. **Backward-Conditioned Simulation Limitation:** The base Kaggle dataset (`data/raw/Bank Customer Churn Prediction.csv`) provides a static `churn` column without verified churn timestamps or historical snapshot dates. Assigning `2025-01-01`–`2025-12-31` as the observation window and `Q1 2026` as a **hypothetical prediction horizon**, while conditionally generating behavioral histories from the existing label with probabilistic overlap, constitutes **backward-conditioned simulation**. This dataset **must NOT** be claimed to represent verified future churn prediction or actual Q1 2026 customer behavior.
2. **Exact Calendar-Year `account_open_date` & Partial Opening Months (`tenure = 0`):** For `tenure` in `{1..10}`, `account_open_date` falls uniformly in `[date(2025 - tenure, 1, 1), date(2025 - tenure, 12, 31)]`. For `tenure = 0` (`413` customers), `account_open_date` falls in `[2025-01-01, 2025-11-30]` (December 2025 openings are truncated so every customer has **at least one full observable calendar month (`2025-12`) plus a partial opening eligible calendar month**; e.g., opening `2025-11-30` yields `1` active day in `2025-11` and `31` days in `2025-12`).
3. **Reproducibility & Layer Separation:** Generated with fixed `random_seed = 42`. Pristine data (`data/synthetic/pristine/`) and row-level `data/synthetic/logs/corruption_log.csv` are gitignored and reserved strictly for Phase 2 blind-cleaning evaluation.

---

## 2. Complete Field Specification Matrix (All 5 Tables + Planned Phase 2 View)

| Table | Column Name | Source | Data Type | Nullable (Processed) | Unit | Canonical Values (Pristine) | Cleaning Fallback (Processed Only) | Valid Range / Constraints | Business Definition & Generation Logic / Assumption |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `customers` | `customer_id` | Kaggle Base | `int64` | No | ID | 10,000 unique IDs (15565701–15815690) | — | Unique positive 8-digit integer | Original primary key from Kaggle 'Bank Customer Churn Prediction' dataset; untouched global join key across all tables. |
| `customers` | `credit_score` | Kaggle Base | `int64` | No | Score | Continuous integer score | — | [350, 850] | Original Kaggle customer credit score reflecting creditworthiness; unmodified. |
| `customers` | `country` | Kaggle Base | `string` | No | Country | France, Germany, Spain | — | 3 Eurozone markets (5,014 / 2,509 / 2,477) | Original customer country of residence; grounds Eurozone EUR assumption for synthetic monetary fields and regional mapping. |
| `customers` | `gender` | Kaggle Base | `string` | No | Category | Male, Female | — | Male (5,457), Female (4,543) | Original customer demographic gender attribute; unmodified. |
| `customers` | `age` | Kaggle Base | `int64` | No | Years | Adult customer age | — | [18, 92] | Original customer age (12 customers > 80, 2 > 90; 0 invalid < 18). Valid elderly accounts retained; conditions synthetic device_os and channel propensities. |
| `customers` | `tenure` | Kaggle Base | `int64` | No | Years | Completed years with bank | — | [0, 10] (413 rows with tenure = 0) | Original completed years with the bank; governs exact calendar-year account_open_date derivation and eligible observation months. |
| `customers` | `balance` | Kaggle Base | `float64` | No | Numeric (EUR-aligned*) | Non-negative balance | — | [0.00, 250898.09] (36.17% are 0.00) | Original Kaggle account balance (*Kaggle does not declare currency; treated as currency-aligned numeric). Zero balances are legitimate banking states and never dropped. |
| `customers` | `products_number` | Kaggle Base | `int64` | No | Count | 1, 2, 3, 4 | — | [1, 4] | Original number of active bank products held; scales synthetic transaction frequency and support-ticket arrival rate. |
| `customers` | `credit_card` | Kaggle Base | `int64` | No | Binary Flag | 0, 1 | — | {0, 1} (70.55% = 1) | Original indicator of credit card ownership; mildly elevates synthetic purchase volume and Card & Payment ticket share. |
| `customers` | `active_member` | Kaggle Base | `int64` | No | Binary Flag | 0, 1 | — | {0, 1} (51.51% = 1) | Original bank-defined active status; conditions synthetic monthly dormancy probability, transaction frequency, and mobile app logins. |
| `customers` | `estimated_salary` | Kaggle Base | `float64` | No | Numeric (EUR-aligned*) | Positive numeric estimate | — | [11.58, 199992.48] (4 rows < 100) | Original estimated annual salary (*Kaggle does not declare currency). Extreme low values (< 100) are preserved and documented rather than deleted; softly scales synthetic transaction amounts. |
| `customers` | `churn` | Kaggle Base | `int64` | No | Binary Target | 0 (Stayed), 1 (Churned) | — | {0, 1} (20.37% churn) | Existing static Kaggle target label assumed to map to hypothetical Q1 2026 prediction horizon (not a verified Q1 2026 outcome; see Limitations). |
| `customer_metadata` | `customer_id` | Synthetic | `int64` | No | ID | Exact 1-to-1 match with customers | — | 10,000 unique IDs (PK & FK) | 1-to-1 foreign key linking extended account metadata to customers without modifying the raw Kaggle CSV. |
| `customer_metadata` | `account_open_date` | Synthetic | `datetime64[ns] (date)` | No | ISO Date (YYYY-MM-DD) | Calendar date consistent with tenure | — | [2015-01-01, 2025-11-30] | Generated via Faker (seed=42) using exact calendar years: tenure in 1..10 -> uniform in [date(2025-tenure,1,1), date(2025-tenure,12,31)]; tenure=0 -> uniform in [2025-01-01, 2025-11-30] (Dec 2025 truncated so each new customer has a partial opening month plus full Dec 2025). |
| `customer_metadata` | `branch_region` | Synthetic | `string` | No | Region | 5 authentic regions per country (France, Germany, Spain) | — | 15 canonical European regions mapped strictly to customers.country | Population-weighted categorical draw strictly conditioned on customers.country (e.g., Ile-de-France for France, Bavaria/NRW for Germany, Madrid/Catalonia for Spain). |
| `customer_metadata` | `device_os` | Synthetic | `string` | No (Processed) | Category | iOS, Android, Web Only | Unknown | 3 canonical platforms (+ Unknown cleaning fallback in processed) | Multinomial draw conditioned on age and active_member (younger cohorts skew heavily toward Android/iOS; older cohorts have higher Web Only share). Web Only customers cannot use Mobile App but may use Internet Banking, ATM, and Branch. |
| `transactions` | `transaction_id` | Synthetic | `string` | No | ID | Pattern ^TXN-[0-9]{8}$ | — | Unique sequential ID per transaction | Unique ledger primary key assigned to each base transaction and each linked refund record. |
| `transactions` | `customer_id` | Synthetic | `int64` | No | ID | Valid FK in customers.customer_id | — | 15565701–15815690 | Foreign key linking each ledger event to its account holder. |
| `transactions` | `transaction_timestamp` | Synthetic | `datetime64[ns]` | No | Timestamp (YYYY-MM-DD HH:MM:SS) | Within customer's 2025 eligible window | — | [max(2025-01-01 00:00:00, account_open_date), 2025-12-31 23:59:59] | Monthly frequency via Negative Binomial (active_member, products, credit_card, individual Log-Normal heterogeneity, European seasonality, Markov dormancy, and overlapping probabilistic late-2025 drift). Intraday hour conditioned on channel (Branch 09-16h; ATM 07-22h; digital 24h weighted). |
| `transactions` | `transaction_amount` | Synthetic | `float64` | No | EUR (synthetic assumption) | Positive EUR for non-refunds; Negative EUR strictly for refund | — | Non-refund: [0.50, 50000.00]; Refund: [-50000.00, -0.50] | Type-specific Log-Normal distribution softly scaled by estimated_salary, balance, and customer spend random effect (ATM withdrawals snapped to EUR 10 increments, [10, 2000]). Refunds are negative EUR (-100% full or partial fractions) capped so cumulative abs(refunds) <= parent purchase amount. Deposit is positive inflow and excluded from spending. |
| `transactions` | `transaction_type` | Synthetic | `string` | No | Category | purchase, transfer, bill_payment, atm_withdrawal, deposit, refund | — | 6 canonical banking transaction types | Sampled conditionally on transaction_channel (atm_withdrawal occurs exclusively on ATM; deposit on Branch/ATM; purchase/bill_payment/transfer mainly digital/Branch). ~3.0% of eligible purchases trigger 1 or 2 linked refund rows. |
| `transactions` | `transaction_channel` | Synthetic | `string` | No (Processed) | Category | Mobile App, Internet Banking, ATM, Branch | Unknown | 4 canonical channels (+ Unknown cleaning fallback in processed) | Customer-specific Dirichlet preference weights conditioned on device_os and age. Web Only has 0% Mobile App weight (uses Internet Banking, ATM, Branch). Distinct from app_login_count. Phase 2 infers ATM deterministically only for atm_withdrawal; never uses customer modal channel. |
| `transactions` | `related_transaction_id` | Synthetic | `string` | Yes (Structural) | ID (Self-FK) | Parent purchase transaction_id for refund; NULL for all other types | — | Valid purchase transaction_id of same customer (if refund) else NULL | Self-referencing foreign key linking every refund to its original 2025 purchase with refund_timestamp > parent_timestamp and cumulative abs(refunds) <= parent_amount. Structural NULL for non-refunds. Phase 2 cascades quarantine if parent purchase is invalidated. |
| `transactions` | `is_suspected_duplicate` | Derived QA Flag (Phase 2 Processed Only) | `bool` | No (Processed) | Boolean | Absent in pristine & raw | False (default), True (ambiguous near-duplicate) | {False, True} | Added exclusively in Phase 2 data/processed/transactions.parquet. Flags ambiguous near-duplicates (distinct transaction_id, matching customer/amount/type/channel within <= 10s) without auto-deleting them; flagged copies also exported to data/synthetic/quarantine/. |
| `monthly_app_usage` | `customer_id` | Synthetic | `int64` | No | ID | Valid FK in customers.customer_id | — | Composite PK (1/2) & FK | Links monthly mobile app engagement records to each customer. |
| `monthly_app_usage` | `month` | Synthetic | `string` | No | Calendar Month (YYYY-MM) | 2025-01 through 2025-12 | — | Every eligible open month >= max(2025-01, account_open_month) | Composite PK (2/2). Emits one row per eligible calendar month for all 10,000 customers, including zero-login/dormant months and all Web Only customers. Opening month for tenure=0 may be partial. |
| `monthly_app_usage` | `app_login_count` | Synthetic | `int64` | No (Processed) | mobile app logins/month | Non-negative integer | — (integer-safe imputation in Phase 2) | [0, 200] | Measures mobile application logins ONLY (excludes Internet Banking web logins). Strictly 0 for Web Only. For iOS/Android: Mobile App tx count + Negative Binomial non-transactional logins (scaled by exposure, dormancy, and overlapping late-2025 drift). Phase 2 imputation guarantees int64 >= 0. |
| `monthly_app_usage` | `failed_login_count` | Synthetic | `int64` | No | failed mobile logins/month | Non-negative integer | — | [0, 30] | Strictly 0 for Web Only. For iOS/Android: zero-inflated Poisson capturing digital authentication friction, elevated modestly during disengagement/false-alarm periods. |
| `monthly_app_usage` | `avg_session_duration_sec` | Synthetic | `float64` | Yes (Structural) | seconds/session | Positive float when app_login_count > 0; NULL when app_login_count == 0 | — (structural NULL preserved) | [15.0, 3600.0] or structural NULL | Gamma(shape=3.2, scale=60.0) clipped to [15, 3600] when app_login_count > 0. Strictly structural NULL whenever app_login_count == 0 (dormant months and Web Only customers). |
| `support_tickets` | `ticket_id` | Synthetic | `string` | No | ID | Pattern ^TKT-[0-9]{6}$ | — | Unique sequential ticket ID | Primary key for customer support ticket records, ordered chronologically. |
| `support_tickets` | `customer_id` | Synthetic | `int64` | No | ID | Valid FK in customers.customer_id | — | 15565701–15815690 | Foreign key linking each service complaint ticket to the customer. |
| `support_tickets` | `ticket_date` | Synthetic | `datetime64[ns] (date)` | No | ISO Date (YYYY-MM-DD) | Within customer's 2025 eligible window | — | [max(2025-01-01, account_open_date), 2025-12-31] | Monthly Poisson arrival rate (~0.048/month base, scaled by exposure, failed_login_count, products_number >= 3, and overlapping late-2025 drift). |
| `support_tickets` | `issue_category` | Synthetic | `string` | No (Processed) | Category | App Technical Issue, Card & Payment, Fee Dispute, Transfer Delay, Account Access, General Inquiry | Unspecified | 6 canonical CRM categories (+ Unspecified cleaning fallback in processed) | Multinomial conditioned on device_os (minimal App Technical Issue for Web Only), credit_card ownership, and failed_login_count. |
| `support_tickets` | `resolution_status` | Synthetic | `string` | No | Category | Resolved, Escalated, Open | — | 3 ticket resolution states at as_of_date (2025-12-31) | Time-dependent status probabilities: earlier tickets are mostly Resolved/Escalated; tickets opened in late December (2025-12-18 to 2025-12-31) have higher probability of still being Open at cutoff. |
| `support_tickets` | `resolution_hours` | Synthetic | `float64` | Yes (Structural) | Hours | Positive float when Resolved/Escalated; NULL when Open | — (structural NULL preserved) | [0.5, 720.0] or structural NULL | Log-Normal draw (shorter median for Resolved, longer for Escalated). Strictly structural NULL whenever resolution_status == 'Open'. |
| `bank_churn_clean (Phase 2 View)` | `12 base + clean behavioral aggregates` | Derived Clean View (Phase 2) | `Mixed (snake_case)` | Per-column spec (finalized in v1.0-clean) | EUR / counts / ratios / days | 10,000 rows (1 row / customer_id) | — | Zero encoding, scaling, or SMOTE applied | Customer-level clean summary table built in Phase 2 from the 5 cleaned tables to align directly with docs/TEAM_CONTRACT.md and models/model_manifest.template.json for ML pipelines and single-customer FastAPI/Streamlit lookup. |

---

## 3. Entity Relationships, Grain & Structural-Null Catalog

| Table | Grain | Primary Key | Foreign Key(s) | Structural Null Fields (Legitimate — Preserve) |
| :--- | :--- | :--- | :--- | :--- |
| `customers` | 1 row / customer (`10,000`) | `customer_id` | — | None |
| `customer_metadata` | 1 row / customer (`10,000`) | `customer_id` | `customer_id` → `customers` | None |
| `transactions` | 1 row / transaction (`~400k–550k`) | `transaction_id` | `customer_id` → `customers`; `related_transaction_id` → `transactions.transaction_id` | `related_transaction_id` is `NULL` for all non-refund types |
| `monthly_app_usage` | 1 row / customer / **eligible month** (`~117.5k`) | `(customer_id, month)` | `customer_id` → `customers` | `avg_session_duration_sec` is `NULL` whenever `app_login_count == 0` (dormant months & `Web Only`) |
| `support_tickets` | 1 row / ticket (`~6k–10k`) | `ticket_id` | `customer_id` → `customers` | `resolution_hours` is `NULL` whenever `resolution_status == 'Open'` |

---

## 4. Transaction Taxonomy, Sign Conventions & Channel Rules

### 4.1 Transaction Types & RFM Monetary Accounting
| `transaction_type` | Sign (`EUR`) | Cash-Flow Role | Included in Purchase Spending? |
| :--- | :--- | :--- | :--- |
| `purchase` | Positive (`> 0`) | Merchant spending outflow | Yes (`gross_purchase_amount`) |
| `refund` | Negative (`< 0`) | Purchase reimbursement linked via `related_transaction_id` | Yes (`total_refund_amount`, offsets `purchase`) |
| `bill_payment` | Positive (`> 0`) | Recurring utility/bill outflow | Tracked separately |
| `transfer` | Positive (`> 0`) | Outgoing account/P2P transfer | Tracked separately |
| `atm_withdrawal` | Positive (`> 0`) | Cash withdrawal (strictly `ATM` channel) | Tracked separately |
| `deposit` | Positive (`> 0`) | **Cash inflow (credit)** | **No — MUST NOT be counted as spending** |

- **RFM Monetary Formulas:** `gross_purchase_amount = sum(purchase)`, `total_refund_amount = sum(refund)` (negative EUR), `net_spending = gross_purchase_amount + total_refund_amount`, `total_deposit_inflow = sum(deposit)`.
- **Refund Integrity:** Every refund references an existing 2025 `purchase` of the same customer (`refund_timestamp > parent_timestamp`), and cumulative `sum(abs(refund_amount)) <= parent_purchase_amount`.

### 4.2 Channel Coherence & `Web Only` Permissions
- **4 Canonical `transaction_channel` Values:** `Mobile App`, `Internet Banking`, `ATM`, `Branch` (processed fallback sentinel only: `Unknown`).
- **Distinction From App Logins:** `transaction_channel` records how a financial transaction was performed; `monthly_app_usage.app_login_count` tracks **mobile application logins only**.
- **`Web Only` Customers:** Prohibited from `Mobile App` (`0` Mobile App transactions; `app_login_count = 0`; `failed_login_count = 0`; structural `NULL` for `avg_session_duration_sec`). Online transactions use `Internet Banking`; `ATM` and `Branch` are explicitly permitted.
- **6 Canonical `support_tickets.issue_category` Values:** `App Technical Issue`, `Card & Payment`, `Fee Dispute`, `Transfer Delay`, `Account Access`, `General Inquiry` (processed fallback sentinel only: `Unspecified`).

---

## 5. High-Level Raw Quality Categories & Changelog

- **Raw Layer (`data/synthetic/raw/`):** Intentionally contains system-level banking ETL failure categories (gateway exact & near-duplicates, partner/CRM label drift, SDK/feed missing values, sign-flip/negative-counter bugs, clock-skew temporal violations) documented at a high level in `docs/data_quality_known_issues.md`. Row-level corruption logs remain restricted to Phase 2 evaluation.
- **Changelog:**
  - `v1.0-raw` (Phase 1 / Handoff 1): Initial complete English Data Dictionary synchronized with `Intro-to-Business-Analytics` repository layout (`de/data-pipeline`).
  - `v1.0-clean` (Phase 2 / Handoff 2 — Planned): Will add verified cleaning statistics and exact field list for `data/processed/bank_churn_clean.parquet`.
