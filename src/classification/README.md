# Churn Classification (`src/classification/`)

- **Owner:** ML Engineer — Classification (Module 4 & Module 5 — Branch A)
- **Git Branch:** `ml/churn-classification`
- **Status:** Complete (Checkpoint 2 Ready for `main` after Segmentation merges first per `docs/GIT_WORKFLOW.md`)
- **Integration Mode:** `independent`
- **Fixed Seed:** `42`

## Module Structure

| File | Responsibility |
| :--- | :--- |
| `config.py` | Paths, reproducibility constants, 35 canonical input feature lists (`10` base Kaggle + `25` synthetic), structural-null list, and manifest labels. |
| `features.py` | Joblib-safe `ChurnFeatureEngineer` (declining Q4 tx/login trends, RFM monetary ratios keeping `deposit` separate from `net_spending`, structural-null flags, non-linear age/product risk interactions, pandas nullable dtype normalization), `ColumnSelector`, and `build_preprocessor()`. |
| `feature_selection.py` | Train-only collinearity audit (`\|r\| >= 0.90`), Mutual Information + 5-fold OOF permutation importance ranking, and 4-way feature set ablation (`kaggle_only`, `kaggle_plus_synthetic_raw`, `all_engineered`, `selected_engineered`). |
| `pipeline.py` | Joblib-safe `ThresholdClassifier` (`ClassifierMixin, BaseEstimator`, `_estimator_type="classifier"` for scikit-learn 1.6+) and `build_full_pipeline()` supporting leak-free in-fold `SMOTE` via `imblearn.pipeline.Pipeline`. |
| `evaluate.py` | Classification metrics (`ROC-AUC`, `PR-AUC`, `Brier`, `Precision`, `Recall`, `F1`, `F2`), OOF threshold optimization, decile lift / cumulative capture table, and subgroup audit. |
| `manifest.py` | Builds `models/model_manifest.json` from untouched `models/model_manifest.template.json` (removes placeholder, writes all 35 real features, `decision_threshold`, `risk_tiers`, and held-out `baseline_metrics`). |
| `train.py` | End-to-end deterministic CLI entrypoint: ablation → 12-candidate CV leaderboard → boosting hyperparameter tuning + calibration check → held-out test evaluation → artifact export → MLOps handoff smoke tests. |

## Reproducible Command

Run from repository root (`Intro-to-Business-Analytics-main/`):

```bash
python -m src.classification.train
```

- Runtime: ~10 minutes on CPU (includes 5-fold OOF permutation ranking, 4-way ablation, 12-candidate CV benchmark, `RandomizedSearchCV` for XGBoost & LightGBM, calibration checks, and test-set permutation importance).
- Additional dependencies appended to root `requirements.txt`: `imbalanced-learn==0.14.2` (compatible with `scikit-learn 1.10.0` used by both Classification & Segmentation), `xgboost==3.0.5`, `lightgbm==4.6.0`.

## Final Model Summary

- **Feature Set:** `selected_engineered` (`62` features — pruned 8 collinear/high-cardinality columns: `branch_region`, `gross_purchase_amount`, `tx_count_12m`, `tx_count_q1q3`, `tx_monthly_avg`, `app_logins_12m`, `app_logins_q1q3`, `app_logins_monthly_avg`). Customers opened in Q4 2025 (`eligible_months_2025 <= 3`) receive neutral trends (`trend_ratio = 1.0`, `trend_diff = 0.0`) because no Q1–Q3 baseline exists.
  - `LogisticRegression` CV lift: `0.7624` (`kaggle_only`) → `0.8618` ROC-AUC (`selected_engineered`).
  - `XGBoost` CV lift: `0.8652` (`kaggle_only`) → `0.8677` ROC-AUC / `0.7047` PR-AUC / `0.1009` Brier (`selected_engineered`).
- **Champion Model:** `LightGBM_tuned` (unresampled; uncalibrated beat both `sigmoid` and `isotonic` on Brier score and ROC-AUC; OOF-optimal F1 `decision_threshold = 0.28`).
- **5-Fold CV (`X_train`, 8,000 rows):** `ROC-AUC = 0.8694` | `PR-AUC = 0.7053` | `Brier = 0.1010` | `Best F1 = 0.6370`.
- **Held-Out Test (`X_test`, 2,000 rows):**
  - At `threshold = 0.28`: **`ROC-AUC = 0.8728` | `PR-AUC = 0.7185` | `Brier = 0.0990` | `Precision = 0.6000` | `Recall = 0.6781` | `F1 = 0.6367`**
  - At default `threshold = 0.50`: `Precision = 0.7917` | `Recall = 0.4668` | `F1 = 0.5873`
  - **Targeting Lift:** Top 10% = **`4.10x`** lift (`41.0%` churn capture); Top 20% = `64.6%`; Top 30% = `75.7%`.

## Handoff Artifacts

- `models/churn_pipeline.joblib` (`0.264 MB`, pickled on Python `3.12.16` / `scikit-learn 1.10.0`)
- `models/reference_data.parquet` (`2,000 rows × 36 cols`: 35 inputs + `churn`)
- `models/model_manifest.json` (merge-safe updates preserving `segments`, `"segmentation"` `used_by`, and any segmentation-only derived features; contract-aligned `min`/`max` bounds per `docs/data_dictionary.md`; cross-field consistent defaults; auto-sets `stage: "ready_for_mlops"` when real personas exist, else `"classification_ready"`)
- `notebooks/03_classification/01_feature_engineering_and_selection.ipynb` (Module 4)
- `notebooks/03_classification/02_churn_modeling_and_evaluation.ipynb` (Module 5A)
- `notebooks/03_classification/experiment_results.json`

## Methodological Limitation

Because the base Kaggle dataset contains a static `churn` column without a verified event timestamp, synthetic behavioral histories are **backward-conditioned** on `churn` under a hypothetical `Q1 2026` forecast horizon. Metrics validate pipeline rigor on this simulated dataset and must not be claimed as verified live Q1 2026 outcomes.

> **Environment Verified:** Built and verified natively on **Python `3.12.16`** (`scikit-learn 1.10.0`, `scipy 1.18.1`, `numpy 2.5.5`, `pandas 2.3.3`, `imbalanced-learn 0.14.2`, `xgboost 3.0.5`, `lightgbm 4.6.0`, `joblib 1.6.0`) matching `docs/TEAM_CONTRACT.md` and `ml/customer-segmentation`.
