# Customer Churn Prediction & Segmentation for a Digital Bank

An end-to-end **Business Analytics** product mirroring the full industry analytics lifecycle — from raw Kaggle profile data and realistic multi-system synthetic behavioral feeds to blind data cleaning, feature engineering, dual-branch ML modeling, containerized API deployment, an Executive Banking Streamlit lookup workbench, and automated **Evidently `0.7.x`** drift & performance monitoring.

> **Business Question:** *"Which customers are likely to churn in the next quarter, and which segment do they belong to, so that retention efforts can be targeted effectively?"*

---

## 1. Live Deployment Links (Module 6 & Module 7)

| Deliverable | Platform | Live URL |
| :--- | :--- | :--- |
| **FastAPI Inference & Monitoring API (Swagger UI)** | Render.com (Docker Free Tier, 512 MB RAM) | https://digital-bank-churn-api.onrender.com/docs *(Health: [`/health`](https://digital-bank-churn-api.onrender.com/health))* |
| **Bank-Staff Lookup & Monitoring Workbench** | Streamlit Community Cloud | https://intro-to-business-analytics.streamlit.app/ |
| **Latest Evidently HTML Drift Report** | Render.com API | https://digital-bank-churn-api.onrender.com/monitoring/report/latest |

> **First-load note (Render Free Tier Cold Start):** The backend API spins down after 15 minutes of inactivity. If you are the first visitor after an idle period, please allow **~45–60 seconds** for the API container to wake up (or open [`/health`](https://digital-bank-churn-api.onrender.com/health) first, then click **Refresh Live Data** in the Streamlit sidebar).
>
> **New to the dashboard (non-technical guide)?** Read the 2-minute plain-English walkthrough in [docs/WEB_USER_GUIDE.md](docs/WEB_USER_GUIDE.md) — covers how to read every tab, KPI, risk gauge, persona card, and drift alert without any ML jargon.

---

## 2. Production Architecture & Model Performance

```text
  [Data Engineer]                   [ML Engineers]                         [MLOps Lead]
  Kaggle Base (10k)                 Classification (Mod 4–5A)              FastAPI + Evidently 0.7.x
        +                    ───►   LightGBM_tuned (threshold=0.28)  ───►  Docker (dynamic $PORT)
  12m Synthetic Feeds               Held-out ROC-AUC 0.8728, F1 0.6367     Render.com Free Tier
        │                                                                           ▲
  Blind Cleaning (Mod 3)            Segmentation (Mod 5B)                           │ REST JSON / CSV
  bank_churn_clean.parquet   ───►   KMeans (k=3 personas)            ───────────────┘
  (10,000 × 37, v1.0-clean)         Silhouette 0.243, Stability 0.966               │
                                                                           Streamlit Workbench UI
                                                                           Streamlit Community Cloud
```

### Champion Models (`models/model_manifest.json` — `stage: ready_for_mlops`, `integration_mode: independent`)
- **Branch A — Churn Classification (`models/churn_pipeline.joblib`):**
  - **Champion:** `LightGBM_tuned` (uncalibrated, wrapped in `ThresholdClassifier` with OOF F1-optimal cutoff `0.28`).
  - **Held-Out Test (`n = 2,000`, `models/reference_data.parquet`):** **`ROC-AUC = 0.8728`** | **`PR-AUC = 0.7185`** | **`Brier = 0.0990`** | **`Precision = 0.6000`** | **`Recall = 0.6781`** | **`F1 = 0.6367`** | **Top-10% Lift = `4.10x`** (`41.0%` churn capture).
  - **Per-Customer Explainability:** Exact grouped **LightGBM TreeSHAP** (`pred_contrib=True`) log-odds attributions served directly via `/predict`.
- **Branch B — Customer Segmentation (`models/segmentation_pipeline.joblib`):**
  - **Champion:** `KMeans (k = 3)` on 6 behavioral/RFM inputs derived consistently from the 35 canonical features (`Silhouette = 0.243`, `Stability = 0.966`).
  - **Personas:**
    - `C0` — **Occasional digital customers** (`3,657` customers, `24.67%` observed churn)
    - `C1` — **Frequent digital customers** (`4,329` customers, `14.07%` observed churn)
    - `C2` — **Low-app customers** (`2,014` customers, `26.12%` observed churn)
- **Model Monitoring & Retraining Triggers (`mlops/monitoring/`):**
  - Compares incoming batches against `models/reference_data.parquet` (`n = 2,000`) using **Evidently `0.7.x`** (`DataDriftPreset` + `ClassificationPreset`).
  - **Triggers:** `min_samples >= 30`; `WARNING` at `>= 25%` drifted features; `RETRAIN_REQUIRED` at `>= 40%` drifted features OR `ROC-AUC drop >= 0.05` OR `F1 drop >= 0.07`.
  - Cold-start pre-seeded across 3 progressive Q1 2026 periods (`Month 1: OK` → `Month 2: WARNING` → `Month 3: RETRAIN_REQUIRED`) at Docker image build time.

---

## 3. Team Roles, Branches & Repository Structure

| Role | Modules | Git Branch | Primary Workspace |
| :--- | :--- | :--- | :--- |
| **Data Engineer** | Module 1 (Synthetic Data & Data Dictionary), Module 3 (Blind Cleaning) | `de/data-pipeline` | `data/synthetic/`, `data/processed/`, `src/data_engineering/`, `notebooks/01_data_engineering/`, `docs/data_dictionary.*` |
| **Data Analyst** | Module 2 (EDA & Visualization) | `da/eda-visualization` | `src/eda/`, `notebooks/02_eda/`, `reports/figures/` |
| **ML Engineer — Classification** | Module 4 (Feature Engineering), Module 5A (Churn Model) | `ml/churn-classification` | `src/classification/`, `notebooks/03_classification/`, `models/churn_pipeline.joblib`, `models/reference_data.parquet` |
| **ML Engineer — Segmentation** | Module 5B (Clustering & Personas) | `ml/customer-segmentation` | `src/segmentation/`, `notebooks/04_segmentation/`, `models/segmentation_pipeline.joblib`, `models/sample_customers.csv` |
| **MLOps Lead** | Module 6 (FastAPI, Streamlit, Docker, Cloud), Module 7 (Evidently Monitoring) | `mlops/deploy-monitoring` | `mlops/`, `.streamlit/`, `models/model_manifest.json` |

```text
.
├── .streamlit/config.toml              # Executive Light Banking Streamlit theme (root for Streamlit Cloud)
├── data/
│   ├── raw/                            # Read-only base Kaggle CSV (10,000 rows × 12 cols)
│   ├── synthetic/                      # Raw multi-system synthetic feeds, logs, quarantine
│   └── processed/                      # Validated v1.0-clean tables + bank_churn_clean.parquet (10k × 37)
├── src/
│   ├── data_engineering/               # Two-phase reproducible generation & blind-cleaning pipeline
│   ├── eda/                            # Exploratory data analysis utilities
│   ├── classification/                 # Feature engineering, ablation, LightGBM training & manifest builder
│   └── segmentation/                   # Behavioral aggregation, 6-method benchmark, KMeans export & tests
├── notebooks/                          # Module 1–5 analysis & audit notebooks
├── models/                             # Production pipelines, merged model_manifest.json, reference & lookup CSV
├── mlops/
│   ├── api/                            # FastAPI service, TreeSHAP explainability & pinned runtime requirements
│   ├── monitoring/                     # Evidently 0.7.x engine, SQLite storage, 3-period pre-seeder & notebook
│   ├── ui/                             # Lightweight 4-tab Executive Banking Streamlit workbench
│   ├── deploy/                         # Dockerfiles & docker-compose.yml (API :7860 + UI :8501)
│   └── tests/                          # Automated API, segmentation parity & monitoring pytest suite
├── docs/                               # Web User Guide, Data Dictionary (.md/.xlsx), contract, cleaning & team guides
├── reports/                            # Figures, final PDF report & PPTX slides (Module 8)
├── render.yaml                         # Render.com Docker Blueprint (Free Tier, Singapore region, /health)
├── requirements.txt                    # Shared Python 3.12 Data & ML environment
└── README.md
```

---

## 4. Environment & Quickstart (Python 3.12)

Dependencies are intentionally split into 3 focused files to keep cloud deployments fast and within free-tier RAM budgets:
- **`requirements.txt`** — Data Engineering, EDA, and Model Training (`pandas`, `scikit-learn`, `lightgbm`, `xgboost`, `imbalanced-learn`, `faker`, `pyarrow`, `openpyxl`).
- **`mlops/api/requirements.txt`** — Pinned FastAPI + Inference + Evidently `0.7.x` runtime (used by Docker / Render.com).
- **`mlops/ui/requirements.txt`** — Ultra-light Streamlit frontend only (`streamlit`, `requests`, `pandas`, `plotly`, used by Streamlit Community Cloud).

### Option A — Run Full Stack Locally via Docker Desktop (Recommended)
```bash
docker compose -f mlops/deploy/docker-compose.yml up --build
```
- **Streamlit Bank-Staff Workbench:** `http://localhost:8501`
- **FastAPI Interactive Swagger UI:** `http://localhost:7860/docs`
- **Latest Evidently HTML Report:** `http://localhost:7860/monitoring/report/latest`

### Option B — Run Locally in Python 3.12 Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r mlops/api/requirements.txt -r mlops/ui/requirements.txt

# 1. Pre-seed 3 progressive monitoring periods + sample_monitoring_batch.csv
python -m mlops.monitoring.seed_demo

# 2. Run automated MLOps test suite
pytest mlops/tests/test_api.py -v

# 3. Start Backend API (Terminal 1) and Streamlit UI (Terminal 2)
uvicorn mlops.api.main:app --host 0.0.0.0 --port 7860 --reload
streamlit run mlops/ui/app.py
```

### Option C — Deploy Live to Render.com (Docker Free Tier) + Streamlit Community Cloud
1. Merge `mlops/deploy-monitoring` into `main` on GitHub.
2. On [Render Dashboard](https://dashboard.render.com), choose **New + → Blueprint** and connect this repository (auto-reads [render.yaml](render.yaml) + `mlops/deploy/Dockerfile`).
3. Deploy `mlops/ui/app.py` on [Streamlit Community Cloud](https://share.streamlit.io) with `API_URL = "https://digital-bank-churn-api.onrender.com"` in Secrets.

---

## 5. Key Documentation & Governance

- **Web Dashboard User Guide (Non-Technical):** [docs/WEB_USER_GUIDE.md](docs/WEB_USER_GUIDE.md)
- **Data Dictionary:** [docs/data_dictionary.md](docs/data_dictionary.md) & [docs/data_dictionary.xlsx](docs/data_dictionary.xlsx)
- **Data Contract (`v1.0-clean`):** [docs/data_contract.md](docs/data_contract.md)
- **Cleaning Before/After Report:** [docs/cleaning_report.md](docs/cleaning_report.md)
- **Monitoring Walkthrough Notebook:** [mlops/monitoring/01_monitoring_walkthrough.ipynb](mlops/monitoring/01_monitoring_walkthrough.ipynb)
- **Team Handoff & Git Guides:** [docs/TEAM_CONTRACT.md](docs/TEAM_CONTRACT.md), [docs/GIT_WORKFLOW.md](docs/GIT_WORKFLOW.md)

### Methodological Limitation
Because the base Kaggle dataset (`Bank Customer Churn Prediction.csv`) provides a static `churn` indicator without historical event timestamps, 2025 behavioral histories are **probabilistically backward-conditioned** under a hypothetical `Q1 2026` prediction horizon. Evaluation metrics and What-If simulations demonstrate end-to-end analytics and MLOps rigor on simulated data and must not be claimed as verified live Q1 2026 customer outcomes or causal intervention guarantees.
