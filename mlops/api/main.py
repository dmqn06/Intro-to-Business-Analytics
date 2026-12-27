"""Module 6 & 7 — FastAPI Service for Digital Bank Churn Prediction, Segmentation & Monitoring.

Endpoints:
  - GET  /                             API metadata & Swagger docs link
  - GET  /health                       Service health, loaded models & baseline metrics
  - GET  /manifest                     Complete merged models/model_manifest.json
  - GET  /customers/sample             Lookup table of 150 sample customers (35 clean + 5 seg cols)
  - GET  /customers/{customer_id}      Bank-staff single-customer lookup + live prediction
  - POST /predict                      Single customer churn + segment prediction (logged to SQLite)
  - POST /predict/batch                Batch JSON scoring + segment churn summary
  - POST /predict/batch-csv            Batch CSV upload scoring + segment churn summary
  - GET  /monitoring/summary           Evidently monitoring runs (demo_seed + live + uploaded)
  - GET  /monitoring/report/latest     Interactive Evidently HTML report for the latest run
  - GET  /monitoring/report/{run_id}   Interactive Evidently HTML report for a specific run
  - GET  /monitoring/sample-batch      Downloadable sample monitoring CSV batch for quick demos
  - POST /monitoring/evaluate-batch    Upload CSV batch to compute live Evidently drift + trigger status
  - POST /monitoring/evaluate-live     Evaluate accumulated live /predict calls for input drift

Run locally:
    uvicorn mlops.api.main:app --host 0.0.0.0 --port 7860 --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import io
import math
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
import pandas as pd
from pydantic import ValidationError

from mlops.api.model_service import BankAnalyticsModelService
from mlops.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    CustomerFeatures,
    HealthResponse,
    PredictResponse,
    SegmentBatchSummary,
)
from mlops.monitoring.engine import evaluate_monitoring_batch
from mlops.monitoring.seed_demo import ensure_demo_seed_runs
from mlops.monitoring.storage import (
    count_live_predictions,
    fetch_live_predictions_df,
    get_monitoring_run,
    init_db,
    list_monitoring_runs,
    log_prediction,
    log_predictions_batch,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB upload cap for public free-tier safety
MAX_MONITORING_ROWS = 10_000
UPLOAD_CHUNK_BYTES = 64 * 1024


def _read_upload_limited(upload: UploadFile, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    """Read an uploaded file in bounded chunks so oversized bodies fail fast without exhausting RAM."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = upload.file.read(UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(status_code=413, detail=f"Uploaded CSV exceeds the {max_bytes // (1024 * 1024)} MB size limit.")
        chunks.append(chunk)
    return b"".join(chunks)


class AppState:
    service: BankAnalyticsModelService | None = None


state = AppState()


def get_service() -> BankAnalyticsModelService:
    if state.service is None:
        state.service = BankAnalyticsModelService()
    return state.service


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    svc = get_service()
    ensure_demo_seed_runs(
        force=False,
        context={
            "manifest": svc.manifest,
            "reference_df": svc.reference_df,
            "churn_pipeline": svc.churn_pipeline,
            "models_dir": svc.models_dir,
        },
    )
    yield


app = FastAPI(
    title="Digital Bank Customer Churn & Segmentation API",
    description=(
        "Production REST API serving LightGBM Churn Prediction (`threshold=0.28`), "
        "K-Means Behavioral Customer Segmentation (`k=3` personas), and "
        "Evidently 0.7.x Data Drift & Performance Monitoring."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sanitize_non_finite(obj: Any) -> Any:
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_non_finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_non_finite(v) for v in obj]
    return obj


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    encoded = jsonable_encoder(
        exc.errors(),
        custom_encoder={float: lambda v: str(v) if (math.isnan(v) or math.isinf(v)) else v},
    )
    return JSONResponse(status_code=422, content={"detail": _sanitize_non_finite(encoded)})


@app.get("/")
def root() -> dict[str, Any]:
    svc = get_service()
    return {
        "service": "Digital Bank Customer Churn & Segmentation API",
        "model_version": svc.manifest["model_version"],
        "stage": svc.manifest.get("stage", "ready_for_mlops"),
        "selected_model": svc.selected_model,
        "segmentation_model": svc.segmentation_model,
        "docs_url": "/docs",
        "health_url": "/health",
        "monitoring_summary_url": "/monitoring/summary",
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    svc = get_service()
    runs = list_monitoring_runs()
    return HealthResponse(
        status="ok",
        stage=str(svc.manifest.get("stage", "ready_for_mlops")),
        model_version=str(svc.manifest["model_version"]),
        selected_model=svc.selected_model,
        segmentation_model=svc.segmentation_model,
        integration_mode=svc.integration_mode,
        decision_threshold=svc.decision_threshold,
        baseline_metrics=svc.manifest["churn_config"]["baseline_metrics"],
        live_predictions_logged=count_live_predictions(),
        monitoring_runs_count=len(runs),
    )


@app.get("/manifest")
def get_manifest() -> dict[str, Any]:
    return get_service().manifest


@app.get("/customers/sample")
def list_sample_customers(
    customer_id: Optional[int] = Query(default=None, description="Exact customer ID lookup."),
    country: Optional[str] = Query(default=None, description="Filter by country (France, Germany, Spain)."),
    limit: int = Query(default=150, ge=1, le=500),
) -> dict[str, Any]:
    svc = get_service()
    rows = svc.get_sample_customers(customer_id=customer_id, country=country, limit=limit)
    return {"count": len(rows), "customers": rows}


@app.get("/customers/{customer_id}")
def lookup_and_score_customer(customer_id: int) -> dict[str, Any]:
    """Look up a customer from the sample catalog and immediately score churn + persona."""
    svc = get_service()
    rows = svc.get_sample_customers(customer_id=customer_id, limit=1)
    if not rows:
        raise HTTPException(status_code=404, detail=f"Customer ID {customer_id} not found in sample catalog.")
    profile = rows[0]
    prediction = svc.predict_records([profile])[0]
    return {"profile": profile, "prediction": prediction}


@app.post("/predict", response_model=PredictResponse)
def predict_single(
    payload: CustomerFeatures,
    log_predictions: bool = Query(default=True, description="Set false for passive UI preview without incrementing telemetry logs."),
) -> PredictResponse:
    svc = get_service()
    rec = payload.model_dump()
    result = svc.predict_records([rec])[0]

    if log_predictions:
        feature_payload = {k: rec.get(k) for k in svc.churn_feature_names}
        log_prediction(
            features=feature_payload,
            churn_probability=result["churn_probability"],
            predicted_churn=result["predicted_churn"],
            risk_tier=result["risk_tier"],
            segment_id=result["segment_id"],
            persona_name=result["persona_name"],
            customer_id=result["customer_id"],
            source="live_api",
        )
    return PredictResponse(**result)


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(
    payload: BatchPredictRequest,
    log_predictions: bool = Query(default=True, description="Set false for passive UI portfolio preview without incrementing telemetry logs."),
) -> BatchPredictResponse:
    svc = get_service()
    records = [c.model_dump() for c in payload.customers]
    results = svc.predict_records(records)
    pred_models = [PredictResponse(**r) for r in results]
    seg_summary = svc.summarize_batch_by_segment(results)

    if log_predictions:
        log_predictions_batch(
            [
                {
                    "features": {k: rec.get(k) for k in svc.churn_feature_names},
                    "churn_probability": res["churn_probability"],
                    "predicted_churn": res["predicted_churn"],
                    "risk_tier": res["risk_tier"],
                    "segment_id": res["segment_id"],
                    "persona_name": res["persona_name"],
                    "customer_id": res["customer_id"],
                    "source": "live_batch",
                }
                for rec, res in zip(records, results)
            ],
            source="live_batch",
        )
    return BatchPredictResponse(
        count=len(pred_models),
        predictions=pred_models,
        segment_summary=[SegmentBatchSummary(**s) for s in seg_summary],
    )


@app.post("/predict/batch-csv", response_model=BatchPredictResponse)
def predict_batch_csv(
    file: UploadFile = File(..., description="CSV file containing customer feature columns (up to 500 rows)."),
) -> BatchPredictResponse:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")
    content = _read_upload_limited(file)
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc
    if len(df) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains 0 rows.")
    if len(df) > 500:
        raise HTTPException(status_code=400, detail="Batch CSV limit is 500 rows per request.")

    svc = get_service()
    present_cols = [c for c in svc.churn_feature_names if c in df.columns]
    min_cols = max(10, len(svc.churn_feature_names) // 2)
    if len(present_cols) < min_cols:
        raise HTTPException(
            status_code=422,
            detail=(
                f"CSV only contains {len(present_cols)}/{len(svc.churn_feature_names)} expected customer columns "
                f"(require at least {min_cols} canonical v1.0-clean columns)."
            ),
        )

    validated_records: list[dict[str, Any]] = []
    for row_idx, raw_row in enumerate(df.to_dict(orient="records"), start=1):
        clean_row = {k: (None if pd.isna(v) else v) for k, v in raw_row.items()}
        try:
            validated_records.append(CustomerFeatures.model_validate(clean_row).model_dump())
        except ValidationError as exc:
            first_err = exc.errors()[0]
            loc = ".".join(str(x) for x in first_err.get("loc", []))
            raise HTTPException(
                status_code=422,
                detail=f"Row {row_idx} validation failed on '{loc}': {first_err.get('msg')}",
            ) from exc

    results = svc.predict_records(validated_records)
    pred_models = [PredictResponse(**r) for r in results]
    seg_summary = svc.summarize_batch_by_segment(results)

    log_predictions_batch(
        [
            {
                "features": {k: rec.get(k) for k in svc.churn_feature_names},
                "churn_probability": res["churn_probability"],
                "predicted_churn": res["predicted_churn"],
                "risk_tier": res["risk_tier"],
                "segment_id": res["segment_id"],
                "persona_name": res["persona_name"],
                "customer_id": res["customer_id"],
                "source": "live_batch_csv",
            }
            for rec, res in zip(validated_records, results)
        ],
        source="live_batch_csv",
    )
    return BatchPredictResponse(
        count=len(pred_models),
        predictions=pred_models,
        segment_summary=[SegmentBatchSummary(**s) for s in seg_summary],
    )


@app.get("/monitoring/summary")
def monitoring_summary() -> dict[str, Any]:
    svc = get_service()
    runs = list_monitoring_runs()
    latest = runs[-1] if runs else None
    return {
        "baseline_metrics": svc.manifest["churn_config"]["baseline_metrics"],
        "monitoring_thresholds": svc.manifest["monitoring_thresholds"],
        "live_predictions_logged": count_live_predictions(),
        "total_runs": len(runs),
        "latest_status": latest["status"] if latest else "NO_RUNS",
        "latest_run_id": latest["run_id"] if latest else None,
        "runs": [
            {
                **{k: v for k, v in r.items() if k != "report_html_path"},
                "report_url": f"/monitoring/report/{r['run_id']}",
            }
            for r in runs
        ],
    }


@app.get("/monitoring/sample-batch")
def download_sample_monitoring_batch() -> FileResponse:
    sample_path = REPO_ROOT / "mlops" / "monitoring" / "sample_monitoring_batch.csv"
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Sample monitoring CSV not found. Run seed_demo first.")
    return FileResponse(
        path=str(sample_path),
        media_type="text/csv",
        filename="sample_monitoring_batch.csv",
    )


@app.get("/monitoring/report/latest", response_class=HTMLResponse)
def get_latest_monitoring_report() -> HTMLResponse:
    runs = list_monitoring_runs()
    if not runs:
        raise HTTPException(status_code=404, detail="No monitoring reports available yet.")
    return get_monitoring_report(runs[-1]["run_id"])


@app.get("/monitoring/report/{run_id}", response_class=HTMLResponse)
def get_monitoring_report(run_id: str) -> HTMLResponse:
    run = get_monitoring_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Monitoring run '{run_id}' not found.")
    html_path = Path(run["report_html_path"]) if run.get("report_html_path") else None
    if html_path is None or not html_path.exists():
        raise HTTPException(status_code=404, detail=f"HTML report file missing for run '{run_id}'.")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.post("/monitoring/evaluate-batch")
def evaluate_uploaded_batch(
    file: UploadFile = File(..., description="CSV file containing customer feature columns (optional `churn` target column)."),
    period_label: str = Form(default=""),
) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")

    content = _read_upload_limited(file)
    try:
        batch_df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    if len(batch_df) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains 0 rows.")
    if len(batch_df) > MAX_MONITORING_ROWS:
        raise HTTPException(
            status_code=400,
            detail=f"Monitoring CSV exceeds the {MAX_MONITORING_ROWS:,}-row safety limit.",
        )

    svc = get_service()
    label = period_label.strip() or f"Upload ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})"
    try:
        run = evaluate_monitoring_batch(
            current_df=batch_df,
            period_label=label,
            source="uploaded_csv",
            context={
                "manifest": svc.manifest,
                "reference_df": svc.reference_df,
                "churn_pipeline": svc.churn_pipeline,
                "models_dir": svc.models_dir,
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        **{k: v for k, v in run.items() if k != "report_html_path"},
        "report_url": f"/monitoring/report/{run['run_id']}",
    }


@app.post("/monitoring/evaluate-live")
def evaluate_live_logs(
    period_label: str = Query(default="", description="Optional label for this live evaluation run."),
) -> dict[str, Any]:
    svc = get_service()
    records = fetch_live_predictions_df(limit=2000)
    min_samples = int(svc.manifest["monitoring_thresholds"]["min_samples"])
    if len(records) < min_samples:
        raise HTTPException(
            status_code=400,
            detail=f"Need at least {min_samples} live predictions to evaluate drift (currently {len(records)} logged).",
        )
    live_df = pd.DataFrame(records)
    label = period_label.strip() or f"Live API Traffic ({len(live_df)} calls)"
    run = evaluate_monitoring_batch(
        current_df=live_df,
        period_label=label,
        source="live_api",
        context={
            "manifest": svc.manifest,
            "reference_df": svc.reference_df,
            "churn_pipeline": svc.churn_pipeline,
            "models_dir": svc.models_dir,
        },
    )
    return {
        **{k: v for k, v in run.items() if k != "report_html_path"},
        "report_url": f"/monitoring/report/{run['run_id']}",
    }
