"""SQLite persistence layer for live prediction telemetry and Evidently monitoring runs.

Separates `demo_seed` monitoring runs from `live_api`, `live_batch`, `live_batch_csv`,
and `uploaded_csv` records so cold-start demo periods remain cleanly auditable alongside
live production traffic.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]


def get_runtime_dir() -> Path:
    env_dir = os.getenv("RUNTIME_DATA_DIR")
    base = Path(env_dir) if env_dir else (REPO_ROOT / "runtime_data")
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_db_path() -> Path:
    env_db = os.getenv("MONITORING_DB_PATH")
    if env_db:
        p = Path(env_db)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    return get_runtime_dir() / "monitoring.db"


def get_reports_dir() -> Path:
    rdir = get_runtime_dir() / "reports"
    rdir.mkdir(parents=True, exist_ok=True)
    return rdir


def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=15.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db(db_path: Path | None = None) -> Path:
    """Create SQLite tables if they do not exist."""
    path = db_path or get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                customer_id TEXT,
                source TEXT NOT NULL DEFAULT 'live_api',
                churn_probability REAL NOT NULL,
                predicted_churn INTEGER NOT NULL,
                risk_tier TEXT NOT NULL,
                segment_id INTEGER NOT NULL,
                persona_name TEXT NOT NULL,
                features_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS monitoring_runs (
                run_id TEXT PRIMARY KEY,
                period_label TEXT NOT NULL,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL,
                n_samples INTEGER NOT NULL,
                drifted_columns_count INTEGER NOT NULL,
                total_columns INTEGER NOT NULL,
                drift_share REAL NOT NULL,
                roc_auc REAL,
                precision_score REAL,
                recall_score REAL,
                f1_score REAL,
                status TEXT NOT NULL,
                trigger_reasons_json TEXT NOT NULL,
                report_html_path TEXT,
                details_json TEXT NOT NULL
            )
            """
        )
        conn.commit()
    return path


def log_predictions_batch(
    entries: list[dict[str, Any]],
    source: str = "live_batch",
    db_path: Path | None = None,
) -> None:
    """Persist multiple prediction rows in a single SQLite transaction."""
    if not entries:
        return
    path = init_db(db_path)
    ts = datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
    params = [
        (
            ts,
            str(e["customer_id"]) if e.get("customer_id") is not None else None,
            str(e.get("source", source)),
            float(e["churn_probability"]),
            int(e["predicted_churn"]),
            str(e["risk_tier"]),
            int(e["segment_id"]),
            str(e["persona_name"]),
            json.dumps(e["features"], default=str),
        )
        for e in entries
    ]
    with _connect(path) as conn:
        conn.executemany(
            """
            INSERT INTO prediction_logs (
                created_at, customer_id, source, churn_probability,
                predicted_churn, risk_tier, segment_id, persona_name, features_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            params,
        )
        conn.commit()


def log_prediction(
    features: dict[str, Any],
    churn_probability: float,
    predicted_churn: int,
    risk_tier: str,
    segment_id: int,
    persona_name: str,
    customer_id: int | str | None = None,
    source: str = "live_api",
    db_path: Path | None = None,
) -> None:
    log_predictions_batch(
        [
            {
                "features": features,
                "churn_probability": churn_probability,
                "predicted_churn": predicted_churn,
                "risk_tier": risk_tier,
                "segment_id": segment_id,
                "persona_name": persona_name,
                "customer_id": customer_id,
                "source": source,
            }
        ],
        source=source,
        db_path=db_path,
    )


def count_live_predictions(db_path: Path | None = None) -> int:
    path = init_db(db_path)
    with _connect(path) as conn:
        row = conn.execute("SELECT COUNT(*) FROM prediction_logs").fetchone()
    return int(row[0]) if row else 0


def fetch_live_predictions_df(limit: int = 2000, db_path: Path | None = None) -> list[dict[str, Any]]:
    path = init_db(db_path)
    with _connect(path) as conn:
        rows = conn.execute(
            """
            SELECT features_json, churn_probability, predicted_churn, created_at
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for feat_json, prob, pred, ts in rows:
        rec = json.loads(feat_json)
        rec["churn_probability"] = float(prob)
        rec["predicted_churn"] = int(pred)
        rec["_logged_at"] = ts
        out.append(rec)
    return out


def save_monitoring_run(run: dict[str, Any], db_path: Path | None = None) -> None:
    path = init_db(db_path)
    with _connect(path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO monitoring_runs (
                run_id, period_label, created_at, source, n_samples,
                drifted_columns_count, total_columns, drift_share,
                roc_auc, precision_score, recall_score, f1_score,
                status, trigger_reasons_json, report_html_path, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(run["run_id"]),
                str(run["period_label"]),
                str(run["created_at"]),
                str(run["source"]),
                int(run["n_samples"]),
                int(run["drifted_columns_count"]),
                int(run["total_columns"]),
                float(run["drift_share"]),
                run.get("roc_auc"),
                run.get("precision"),
                run.get("recall"),
                run.get("f1"),
                str(run["status"]),
                json.dumps(run.get("trigger_reasons", [])),
                run.get("report_html_path"),
                json.dumps(run.get("details", {})),
            ),
        )
        conn.commit()


def list_monitoring_runs(source: str | None = None, db_path: Path | None = None) -> list[dict[str, Any]]:
    path = init_db(db_path)
    with _connect(path) as conn:
        conn.row_factory = sqlite3.Row
        if source is not None:
            rows = conn.execute(
                "SELECT * FROM monitoring_runs WHERE source = ? ORDER BY created_at ASC, rowid ASC",
                (source,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM monitoring_runs ORDER BY created_at ASC, rowid ASC"
            ).fetchall()

    results: list[dict[str, Any]] = []
    for r in rows:
        results.append(
            {
                "run_id": r["run_id"],
                "period_label": r["period_label"],
                "created_at": r["created_at"],
                "source": r["source"],
                "n_samples": int(r["n_samples"]),
                "drifted_columns_count": int(r["drifted_columns_count"]),
                "total_columns": int(r["total_columns"]),
                "drift_share": float(r["drift_share"]),
                "roc_auc": r["roc_auc"],
                "precision": r["precision_score"],
                "recall": r["recall_score"],
                "f1": r["f1_score"],
                "status": r["status"],
                "trigger_reasons": json.loads(r["trigger_reasons_json"]),
                "report_html_path": r["report_html_path"],
                "details": json.loads(r["details_json"]),
            }
        )
    return results


def get_monitoring_run(run_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    runs = list_monitoring_runs(db_path=db_path)
    for r in runs:
        if r["run_id"] == run_id:
            return r
    return None
