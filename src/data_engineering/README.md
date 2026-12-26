# Data Engineering (`src/data_engineering/`)

- **Owner:** Data Engineer (Module 1 & Module 3)
- **Git Branch:** `de/data-pipeline`
- **Schema Version:** `v1.0-clean` (Checkpoint 1 Complete)
- **Python Environment:** Python 3.12 (`.venv`, see root `requirements.txt`)
- **Fixed Seed:** `42` (`src/data_engineering/config.yaml`)

## Two-Phase Reproducible Pipeline

```bash
# Phase 1: Pristine generation -> raw corruption simulation -> Phase 1 validation -> Data Dictionary
python -m src.data_engineering.run_pipeline --phase 1

# Phase 2: Blind cleaning -> processed validation -> pristine benchmark evaluation -> v1.0-clean docs
python -m src.data_engineering.run_pipeline --phase 2
```

### Phase 1 — Raw Data Generation & Handoff 1 (Module 1)
- Keeps `data/raw/Bank Customer Churn Prediction.csv` strictly untouched.
- Generates pristine 12-month synthetic tables (`data/synthetic/pristine/`, gitignored) and mechanism-driven corrupted raw feeds (`data/synthetic/raw/`) + restricted `data/synthetic/logs/corruption_log.csv` (gitignored).
- Produces `docs/data_contract.md`, `docs/data_dictionary.md`, `docs/data_dictionary.xlsx`, `docs/data_quality_known_issues.md`, and `notebooks/01_data_engineering/01_kaggle_base_audit.ipynb`.

### Phase 2 — Blind Cleaning, Validation & Evaluation (Module 3 — Checkpoint 1)
- `clean_data.py` runs **100% blind** strictly on `data/raw/` and `data/synthetic/raw/` (never reads `pristine/` or `corruption_log.csv`).
- Exports **5 validated normalized tables** (`customers.parquet`, `customer_metadata.parquet`, `transactions.parquet`, `monthly_app_usage.parquet`, `support_tickets.parquet`) + **1 customer-level clean view** (`bank_churn_clean.parquet` & `.csv`, `10,000 × 37`, zero encoding/scaling/SMOTE) into `data/processed/`.
- Exports quarantined invalid records, dependent orphan refunds, and copied ambiguous near-duplicates into `data/synthetic/quarantine/`.
- `validate_data.py` enforces 0 hard-invariant violations across all processed tables and runs multi-seed anti-leakage diagnostics.
- `evaluate_cleaning.py` independently benchmarks `data/processed/` against `data/synthetic/pristine/` and generates `docs/cleaning_report.md` + `data/synthetic/logs/cleaning_evaluation.json`.
- Visual Before/After report lives in `notebooks/01_data_engineering/02_cleaning_before_after_report.ipynb`.
