# Data Engineering (`src/data_engineering/`)

- **Owner:** Data Engineer (Module 1 & Module 3)
- **Git Branch:** `de/data-pipeline`
- **Python Environment:** Python 3.12 (`.venv`, see root `requirements.txt`)
- **Fixed Seed:** `42` (`src/data_engineering/config.yaml`)

## Two-Phase Execution

### Phase 1 — Raw Data Generation, Validation & Handoff 1 (Current)
Generates pristine 12-month synthetic tables (`data/synthetic/pristine/`, gitignored), applies mechanism-driven raw banking ETL incidents (`data/synthetic/raw/`), runs schema/integrity/temporal and multi-seed anti-leakage diagnostics (`data/synthetic/logs/validation_report.json`), and builds synchronized English Data Dictionary deliverables (`docs/data_dictionary.md` and `docs/data_dictionary.xlsx`).

```bash
# Run full Phase 1 pipeline (pristine -> raw -> validation)
python -m src.data_engineering.run_pipeline --phase 1

# Rebuild synchronized Markdown + Excel Data Dictionary
python -m src.data_engineering.build_data_dictionary
```

**Phase 1 Handoff 1 Deliverables (for Data Analyst — Module 2 EDA):**
- `data/raw/Bank Customer Churn Prediction.csv` (untouched Kaggle base)
- `data/synthetic/raw/` (`customer_metadata_raw.csv`, `transactions_raw.parquet`, `monthly_app_usage_raw.parquet`, `support_tickets_raw.csv`)
- `docs/data_contract.md` (`v1.0-raw`)
- `docs/data_dictionary.md` and `docs/data_dictionary.xlsx`
- `docs/data_quality_known_issues.md` (system-level QA overview; row-level `corruption_log.csv` is intentionally withheld for Phase 2 evaluation)
- `notebooks/01_data_engineering/01_kaggle_base_audit.ipynb`

### Phase 2 — Blind Cleaning, Comprehensive Validation & Evaluation (Post-EDA)
Staged intentionally after receiving Module 2 EDA feedback from the Data Analyst and ML Engineers. Will implement `clean_data.py`, `evaluate_cleaning.py`, `data/processed/` (5 normalized tables + `bank_churn_clean.parquet`), and `docs/cleaning_report.md`.
