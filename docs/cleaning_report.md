# Module 3 — Data Cleaning Decisions, Before/After Comparison & Benchmark Report

**Schema Version:** `v1.0-clean`  
**Owner:** Data Engineer (`de/data-pipeline`)  
**Cleaning Principle:** 100% Blind Cleaning (`src/data_engineering/clean_data.py` reads strictly from `data/raw/` and `data/synthetic/raw/`). Post-cleaning benchmark metrics below were computed independently by `src/data_engineering/evaluate_cleaning.py` against `data/synthetic/pristine/` and `data/synthetic/logs/corruption_log.csv`.

---

## 1. Before vs. After Data Quality Summary

| Table | Rows Before (Raw) | Rows After (Processed) | Key Quality Issues Resolved | Preserved Legitimate Edge Cases |
| :--- | :---: | :---: | :--- | :--- |
| `customers` (Kaggle Base) | 10,000 | 10,000 | Non-destructive audit (`0` nulls, `0` dups, `0` negative balances) | `3,617` zero-balance rows (`36.17%`), `age` up to `92`, `4` rows with `estimated_salary < 100` |
| `customer_metadata` | 10,000 | 10,000 | `140` non-canonical `device_os` standardized; `32` missing → `'Unknown'` fallback | All `10,000` customer profiles & exact calendar-year `account_open_date` retained |
| `transactions` | 495,397 | 494,230 | `606` exact dups removed; `7,197` channels normalized; `168` missing ATM inferred & `1070` non-ATM → `'Unknown'`; `530` invalid/out-of-window rows & `31` dependent orphan refunds quarantined; `484` near-dups flagged (not deleted) | `5,629` valid negative `refund` records preserved (`100%` of uncorrupted-parent refunds); high-value Log-Normal tails preserved |
| `monthly_app_usage` | 117,955 | 117,955 | `816` missing + `85` negative `app_login_count` repaired to valid `int64 >= 0` | `30,746` structural NULLs on `avg_session_duration_sec` preserved (`100%` match with `app_login_count == 0`) |
| `support_tickets` | 6,415 | 6,388 | `210` categories standardized; `165` missing → `'Unspecified'`; `35` negative closed `resolution_hours` repaired; `27` out-of-window tickets quarantined | `249` structural NULLs on `Open` ticket `resolution_hours` preserved |
| `bank_churn_clean` *(View)* | — | 10,000 (`37` cols) | 1-row/customer clean analytical view aligned with `TEAM_CONTRACT.md` & `model_manifest.template.json` (`is_suspected_duplicate == False` default; no encoding/scaling/SMOTE) | `deposit` separated from `net_spending`; `gross_purchase_amount` + `total_refund_amount` = `net_spending` |

---

## 2. Documented Cleaning Decisions & Rationale

1. **Exact vs. Ambiguous Near-Duplicates:** Exact duplicates (identical `transaction_id` and fields) are unambiguously ingestion retries and are removed automatically (`606` rows). Ambiguous near-duplicates (distinct `transaction_id` with identical `(customer_id, transaction_amount, transaction_type, transaction_channel)` within `<= 10s`) are **not** auto-deleted because legitimate rapid repeat purchases cannot be ruled out without a gateway idempotency key; they are retained in `data/processed/transactions.parquet` with `is_suspected_duplicate = True` and copied to `data/synthetic/quarantine/ambiguous_near_duplicates.parquet`.
2. **Deterministic-Only Channel Inference (No Modal Imputation):** Missing `transaction_channel` is inferred as `'ATM'` **only** when `transaction_type == 'atm_withdrawal'` (`100%` deterministic banking rule). All other missing channels receive the explicit fallback `'Unknown'` so channel-mix features for Segmentation (Module 5B) are never artificially biased toward a customer's modal channel.
3. **Refund Sign Convention & Cascading Orphan Quarantine:** Negative `transaction_amount` on `refund` rows is preserved as valid business accounting. Non-refund rows with `transaction_amount <= 0` or out-of-window timestamps are quarantined to `data/synthetic/quarantine/invalid_transactions.parquet`. Whenever a parent `purchase` is quarantined, all dependent `refund` rows referencing its `transaction_id` are detected and quarantined to `data/synthetic/quarantine/dependent_or_orphan_refunds.parquet`, guaranteeing `0` orphan `related_transaction_id` references in `processed`.
4. **Integer-Safe Imputation & Structural-Null Preservation:** Missing or negative `app_login_count` values are resolved deterministically to `0` for `Web Only` customers or rows with structural NULL `avg_session_duration_sec`, and via adjacent eligible-month linear interpolation (rounded, clipped `>= 1` when session duration exists, cast strictly to `int64`) for remaining positive-activity rows. All genuine structural NULLs (`avg_session_duration_sec` where `login == 0`, `resolution_hours` where `Open`, `related_transaction_id` on non-refunds) remain untouched.
5. **Preservation of Valid Statistical Extremes & Module 4 Boundary:** Zero-balance accounts (`36.17%`), elderly customers (`age` up to `92`), `4` low-salary Kaggle records (`< 100`), and right-skewed VIP transfers are preserved. No one-hot encoding, feature scaling, or SMOTE is performed here (reserved strictly for Module 4 post-train/test split).

---

## 3. Independent Blind-Cleaning Benchmark Results (Processed vs. Pristine)

| Benchmark Metric | Result | Notes |
| :--- | :---: | :--- |
| Exact Duplicate Removal Recall | **100.00%** (606/606) | All injected exact duplicates removed cleanly |
| Ambiguous Near-Duplicate Flagging Precision / Recall | **100.00% / 100.00%** | TP=484, FP=0, FN=0; `0` auto-deleted |
| Category Standardization Accuracy (`channel` / `device_os` / `issue_category`) | **100.00% / 100.00% / 100.00%** | Exact recovery of canonical domain enums |
| Missing Channel Policy (`atm_withdrawal` → `ATM` / non-ATM → `Unknown`) | **100.00% / 100.00%** | Zero speculative modal imputation |
| Imputed `app_login_count` Fidelity (`int64 >= 0` / Exact Match / MAE / RMSE) | **100% `int64`** · Exact: **20.09%** · MAE: **4.781** · RMSE: **7.341** | Evaluated on 901 corrupted rows |
| Orphan Dependent Refund Detection Recall | **100.00%** (31/31) | `0` orphan `related_transaction_id` left in `processed` |
| Valid Refund Preservation Rate | **100.00%** | All uncorrupted-parent negative refunds preserved identically |

---

## 4. Known Residual Quality Trade-Offs (Transparent Documentation for Downstream ML)

- **Flagged Near-Duplicates (`is_suspected_duplicate == True`):** Retained in `data/processed/transactions.parquet` for full auditability and excluded by default in `data/processed/bank_churn_clean.parquet`. Rare natural repeat transactions occurring within 10 seconds (if any) are visible in `data/synthetic/quarantine/ambiguous_near_duplicates.parquet`.
- **Unrecoverable Missing Labels (`'Unknown'` / `'Unspecified'`):** Rows whose raw channel (non-ATM) or ticket category was missing remain in `processed` with explicit sentinel categories so total transaction counts and ticket counts are preserved without speculative imputation.
- **Quarantined Corrupted Transactions:** A tiny fraction of transactions (`< 0.15%`) with impossible negative non-refund amounts or clock-skew timestamps (plus their dependent refunds) were quarantined to protect monetary and temporal integrity.
