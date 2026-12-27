# MLOps — Model Deployment & Monitoring (`mlops/`)

- **Owner:** MLOps Lead (Modules 6 & 7)
- **Git Branch:** `mlops/deploy-monitoring`
- **Production Models Served:**
  - **Churn Classification:** `LightGBM_tuned` (`models/churn_pipeline.joblib`, `threshold = 0.28`, Held-Out `ROC-AUC = 0.8728`, `Precision = 0.6000`, `Recall = 0.6781`, `F1 = 0.6367`)
  - **Customer Segmentation:** `KMeans (k = 3)` (`models/segmentation_pipeline.joblib`, `3` behavioral personas, `integration_mode = "independent"`)

## Architecture (Split Free-Tier Cloud Deployment)

| Component | Folder | Deployment Target | Responsibility |
| :--- | :--- | :--- | :--- |
| **Backend API** | `mlops/api/` | **Render.com (Docker Free Tier, dynamic `$PORT`, 512 MB RAM)** | FastAPI serving `/predict`, `/predict/batch`, `/predict/batch-csv`, `/customers/{id}`, Swagger `/docs`, and Monitoring endpoints |
| **Monitoring Engine** | `mlops/monitoring/` | Embedded in API container + standalone notebook | Evidently `0.7.x` Data Drift + Classification Performance + SQLite telemetry + 3 pre-seeded cold-start periods (`OK → WARNING → RETRAIN_REQUIRED`) |
| **Bank-Staff Demo UI** | `mlops/ui/` | **Streamlit Community Cloud** (`mlops/ui/app.py` + `mlops/ui/requirements.txt`) | Lightweight 4-tab lookup tool, What-If simulator, batch portfolio scoring, and live Evidently drift viewer |
| **Docker & Deploy** | `mlops/deploy/` + `render.yaml` | Local Docker Desktop + Render.com Blueprint | `Dockerfile`, `Dockerfile.ui`, `docker-compose.yml`, and root `render.yaml` |

## Quick Commands

```powershell
# 1. Pre-seed 3 progressive monitoring periods + sample_monitoring_batch.csv
python -m mlops.monitoring.seed_demo

# 2. Run automated API, segmentation parity & monitoring tests
pytest mlops/tests/test_api.py -v

# 3. Run full stack locally via Docker Desktop (API :7860 + UI :8501)
docker compose -f mlops/deploy/docker-compose.yml up --build
```

See the non-technical dashboard walkthrough in [docs/WEB_USER_GUIDE.md](../docs/WEB_USER_GUIDE.md).
