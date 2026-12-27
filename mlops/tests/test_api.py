"""Automated API, Segmentation Parity & Evidently Monitoring tests (Modules 6 & 7).

Run via:
    pytest mlops/tests/test_api.py -v
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    runtime_dir = tmp_path_factory.mktemp("mlops_runtime")
    os.environ["RUNTIME_DATA_DIR"] = str(runtime_dir)
    os.environ["MONITORING_DB_PATH"] = str(runtime_dir / "test_monitoring.db")

    from mlops.api import main as api_main

    api_main.state.service = None
    with TestClient(api_main.app) as tc:
        yield tc


def test_health_and_root(client: TestClient):
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert r_root.json()["stage"] == "ready_for_mlops"

    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "LGBM" in body["selected_model"]
    assert "KMeans" in body["segmentation_model"]
    assert body["integration_mode"] == "independent"
    assert body["decision_threshold"] == pytest.approx(0.28, abs=1e-4)
    assert body["baseline_metrics"]["roc_auc"] == pytest.approx(0.8728, abs=1e-4)
    assert body["monitoring_runs_count"] >= 3


def test_manifest_and_sample_lookup(client: TestClient):
    m = client.get("/manifest")
    assert m.status_code == 200
    manifest = m.json()
    churn_cols = [f["name"] for f in manifest["features"] if "churn" in f["used_by"]]
    seg_cols = [f["name"] for f in manifest["features"] if "segmentation" in f["used_by"]]
    assert len(churn_cols) == 35
    assert len(seg_cols) == 6
    assert len(manifest["segments"]) == 3

    s = client.get("/customers/sample?limit=5")
    assert s.status_code == 200
    body = s.json()
    assert body["count"] == 5
    first_cust = body["customers"][0]
    for col in churn_cols:
        assert col in first_cust, f"sample_customers.csv missing churn input col: {col}"

    cid = int(first_cust["customer_id"])
    r_lookup = client.get(f"/customers/{cid}")
    assert r_lookup.status_code == 200
    assert r_lookup.json()["prediction"]["customer_id"] == cid


def test_segmentation_derivation_parity():
    """Verify deriving the 6 segmentation inputs from 35 canonical features yields 100% identical cluster IDs."""
    from mlops.api.model_service import BankAnalyticsModelService

    svc = BankAnalyticsModelService()
    df = svc.sample_customers_df.copy()
    direct_preds = svc.segmentation_pipeline.predict(df[svc.seg_input_cols]).astype(int)

    # Strip the 5 pre-computed segmentation cols so ModelService must derive them from the 35 canonical cols
    records_35 = [
        {k: (None if pd.isna(v) else v) for k, v in row.items()}
        for row in df[["customer_id"] + svc.churn_feature_names].to_dict(orient="records")
    ]
    api_preds = [r["segment_id"] for r in svc.predict_records(records_35)]
    assert api_preds == direct_preds.tolist()
    assert set(api_preds) == {0, 1, 2}


def test_predict_single_structural_nulls_and_batch(client: TestClient):
    sample = client.get("/customers/sample?limit=35").json()["customers"]

    # Single customer including explicit Web Only structural NULLs + Unknown fallback
    web_only_payload = dict(sample[0])
    web_only_payload["device_os"] = "Unknown"
    web_only_payload["app_logins_12m"] = 0
    web_only_payload["app_logins_q4"] = 0
    web_only_payload["app_logins_monthly_avg"] = 0.0
    web_only_payload["avg_session_duration_sec_mean"] = None
    web_only_payload["ticket_count_12m"] = 0
    web_only_payload["open_or_escalated_tickets_12m"] = 0
    web_only_payload["avg_resolution_hours"] = None
    for col in ("monthly_transactions", "monthly_net_spending", "monthly_app_logins", "digital_share", "transaction_trend"):
        web_only_payload.pop(col, None)

    r1 = client.post("/predict", json=web_only_payload)
    assert r1.status_code == 200
    p1 = r1.json()
    assert 0.0 <= p1["churn_probability"] <= 1.0
    assert p1["predicted_churn"] in (0, 1)
    assert p1["risk_tier"] in ("Low", "Medium", "High")
    assert p1["segment_id"] in (0, 1, 2)
    assert len(p1["top_risk_factors"]) >= 1
    assert any("log-odds" in d for d in p1["top_risk_factors"])

    # Passive UI preview (log_predictions=false) must NOT increment live_predictions_logged
    before_count = client.get("/health").json()["live_predictions_logged"]
    r_preview = client.post("/predict/batch?log_predictions=false", json={"customers": sample[:5]})
    assert r_preview.status_code == 200
    assert r_preview.json()["count"] == 5
    assert client.get("/health").json()["live_predictions_logged"] == before_count

    # Batch JSON scoring (35 rows -> also populates >= 30 live predictions for /monitoring/evaluate-live)
    r_batch = client.post("/predict/batch", json={"customers": sample})
    assert r_batch.status_code == 200
    b_body = r_batch.json()
    assert b_body["count"] == 35
    assert len(b_body["segment_summary"]) >= 1

    # Batch CSV scoring
    csv_bytes = pd.DataFrame(sample[:5]).to_csv(index=False).encode("utf-8")
    r_csv = client.post("/predict/batch-csv", files={"file": ("batch.csv", csv_bytes, "text/csv")})
    assert r_csv.status_code == 200
    assert r_csv.json()["count"] == 5

    # Strict validation guards: invalid categories, inf, bad CSVs must return 400/422 (never 500) and never pollute SQLite
    logged_before_bad = client.get("/health").json()["live_predictions_logged"]
    bad_cat = dict(sample[0])
    bad_cat["country"] = "Mars"
    assert client.post("/predict", json=bad_cat).status_code == 422

    r_inf = client.post("/predict", content=b'{"balance": 1e309}', headers={"Content-Type": "application/json"})
    assert r_inf.status_code == 422

    bad_cid_df = pd.DataFrame(sample[:1]).assign(customer_id="CUST_1")
    assert client.post("/predict/batch-csv", files={"file": ("bad_cid.csv", bad_cid_df.to_csv(index=False).encode(), "text/csv")}).status_code == 422

    junk_csv = b"foo,bar\n1,2\n"
    assert client.post("/predict/batch-csv", files={"file": ("junk.csv", junk_csv, "text/csv")}).status_code == 422

    bad_age_df = pd.DataFrame(sample[:1]).assign(age=-5)
    assert client.post("/predict/batch-csv", files={"file": ("bad_age.csv", bad_age_df.to_csv(index=False).encode(), "text/csv")}).status_code == 422
    assert client.get("/health").json()["live_predictions_logged"] == logged_before_bad


def test_monitoring_summary_html_upload_and_live(client: TestClient):
    mon = client.get("/monitoring/summary")
    assert mon.status_code == 200
    body = mon.json()
    assert body["total_runs"] >= 3
    demo_statuses = [r["status"] for r in body["runs"] if r["source"] == "demo_seed"]
    assert demo_statuses == ["OK", "WARNING", "RETRAIN_REQUIRED"]

    rep = client.get("/monitoring/report/latest")
    assert rep.status_code == 200
    assert "text/html" in rep.headers["content-type"]
    assert len(rep.text) > 5000

    # Small-sample & medium-sample false-alarm regression check: clean slices from reference_data MUST return OK
    ref_path = Path(__file__).resolve().parents[2] / "models" / "reference_data.parquet"
    ref_full = pd.read_parquet(ref_path)
    for n_clean, seed in [(30, 99), (60, 13), (250, 7)]:
        ref_slice = ref_full.sample(n=n_clean, random_state=seed)
        csv_bytes = ref_slice.to_csv(index=False).encode("utf-8")
        r_up = client.post(
            "/monitoring/evaluate-batch",
            files={"file": (f"clean_{n_clean}.csv", csv_bytes, "text/csv")},
            data={"period_label": f"Pytest Clean Batch n={n_clean}"},
        )
        assert r_up.status_code == 200
        up_body = r_up.json()
        assert up_body["n_samples"] == n_clean
        assert up_body["drift_share"] == 0.0
        assert up_body["status"] == "OK", f"Clean reference slice n={n_clean} false-alarmed: {up_body}"

    # Malformed monitoring CSVs MUST return HTTP 400 (never HTTP 500)
    assert client.post(
        "/monitoring/evaluate-batch",
        files={"file": ("junk.csv", b"foo,bar\n" + b"1,2\n" * 35, "text/csv")},
    ).status_code == 400

    bad_label_df = ref_full.head(40).copy()
    bad_label_df["churn"] = ["Yes" if i % 2 == 0 else "No" for i in range(40)]
    assert client.post(
        "/monitoring/evaluate-batch",
        files={"file": ("str_label.csv", bad_label_df.to_csv(index=False).encode(), "text/csv")},
    ).status_code == 400

    non_bin_df = ref_full.head(40).copy()
    non_bin_df["churn"] = [2 if i % 2 == 0 else 0 for i in range(40)]
    assert client.post(
        "/monitoring/evaluate-batch",
        files={"file": ("nonbin.csv", non_bin_df.to_csv(index=False).encode(), "text/csv")},
    ).status_code == 400

    # Live traffic drift evaluation (using >= 35 logged predictions from previous test)
    r_live = client.post("/monitoring/evaluate-live?period_label=Pytest+Live+Traffic")
    assert r_live.status_code == 200
    live_body = r_live.json()
    assert live_body["source"] == "live_api"
    assert live_body["n_samples"] >= 35
    assert live_body["status"] == "OK"

    # Safety guard: reject non-CSV and oversized payloads cleanly
    r_bad_ext = client.post(
        "/monitoring/evaluate-batch",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert r_bad_ext.status_code == 400
    r_huge = client.post(
        "/monitoring/evaluate-batch",
        files={"file": ("huge.csv", b"a" * (10 * 1024 * 1024 + 10), "text/csv")},
    )
    assert r_huge.status_code == 413
