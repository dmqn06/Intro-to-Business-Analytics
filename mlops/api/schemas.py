"""Strict Pydantic v2 request/response contracts matching models/model_manifest.json (v1.0-clean)."""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


CountryLiteral = Literal["France", "Germany", "Spain"]
GenderLiteral = Literal["Female", "Male"]
DeviceOSLiteral = Literal["Android", "iOS", "Web Only", "Unknown"]
BranchRegionLiteral = Literal[
    "Andalusia",
    "Auvergne-Rhone-Alpes",
    "Baden-Wuerttemberg",
    "Basque Country",
    "Bavaria",
    "Berlin",
    "Catalonia",
    "Hesse",
    "Ile-de-France",
    "Madrid",
    "North Rhine-Westphalia",
    "Nouvelle-Aquitaine",
    "Occitanie",
    "Provence-Alpes-Cote d'Azur",
    "Valencia",
]


class CustomerFeatures(BaseModel):
    """35 canonical input features from data/processed/bank_churn_clean.parquet.

    Optional pre-computed segmentation fields (`monthly_transactions`,
    `monthly_net_spending`, `monthly_app_logins`, `digital_share`,
    `transaction_trend`) are automatically derived from the 35 canonical
    features whenever omitted, ensuring single-profile consistency between
    LightGBM churn scoring and K-Means customer segmentation.
    """

    model_config = ConfigDict(extra="ignore")

    customer_id: Optional[int] = Field(default=None, description="Optional integer bank customer ID for lookup & audit logs.")

    # Base Kaggle Features (10)
    credit_score: int = Field(default=652, ge=350, le=850)
    country: CountryLiteral = Field(default="France", description="France, Germany, or Spain")
    gender: GenderLiteral = Field(default="Male", description="Female or Male")
    age: int = Field(default=37, ge=18, le=100)
    tenure: int = Field(default=5, ge=0, le=10)
    balance: float = Field(default=97198.54, ge=0.0, le=300000.0)
    products_number: int = Field(default=1, ge=1, le=4)
    credit_card: int = Field(default=1, ge=0, le=1)
    active_member: int = Field(default=1, ge=0, le=1)
    estimated_salary: float = Field(default=100193.91, ge=0.0, le=300000.0)

    # Cleaned Customer Metadata (2)
    branch_region: BranchRegionLiteral = Field(default="Ile-de-France")
    device_os: DeviceOSLiteral = Field(default="Android", description="Android, iOS, Web Only, or Unknown")

    # Cleaned Transactional & RFM Aggregates (15)
    eligible_months_2025: int = Field(default=12, ge=1, le=12)
    recency_days: float = Field(default=7.36, ge=0.0, le=365.0)
    tx_count_12m: int = Field(default=40, ge=0, le=500)
    tx_count_q4: int = Field(default=10, ge=0, le=200)
    tx_count_q1q3: int = Field(default=30, ge=0, le=400)
    tx_monthly_avg: float = Field(default=3.33, ge=0.0, le=100.0)
    gross_purchase_amount: float = Field(default=844.93, ge=0.0, le=50000.0)
    total_refund_amount: float = Field(default=0.0, ge=-50000.0, le=0.0)
    net_spending: float = Field(default=844.93, ge=0.0, le=50000.0)
    refund_count_12m: int = Field(default=0, ge=0, le=50)
    total_deposit_inflow: float = Field(default=1261.31, ge=0.0, le=100000.0)
    mobile_app_tx_share: float = Field(default=0.52, ge=0.0, le=1.0)
    internet_banking_tx_share: float = Field(default=0.26, ge=0.0, le=1.0)
    atm_tx_share: float = Field(default=0.13, ge=0.0, le=1.0)
    branch_tx_share: float = Field(default=0.09, ge=0.0, le=1.0)

    # Cleaned Mobile App Engagement Aggregates (5; avg_session_duration_sec_mean is structural-nullable)
    app_logins_12m: int = Field(default=64, ge=0, le=2400)
    app_logins_q4: int = Field(default=15, ge=0, le=600)
    app_logins_monthly_avg: float = Field(default=5.33, ge=0.0, le=200.0)
    failed_logins_12m: int = Field(default=2, ge=0, le=360)
    avg_session_duration_sec_mean: Optional[float] = Field(
        default=190.3,
        ge=15.0,
        le=3600.0,
        description="Structural NULL when customer has 0 mobile app logins (e.g., Web Only).",
    )

    # Cleaned Support Ticket Friction Aggregates (3; avg_resolution_hours is structural-nullable)
    ticket_count_12m: int = Field(default=0, ge=0, le=50)
    open_or_escalated_tickets_12m: int = Field(default=0, ge=0, le=50)
    avg_resolution_hours: Optional[float] = Field(
        default=None,
        ge=0.5,
        le=720.0,
        description="Structural NULL when customer has 0 closed/escalated tickets.",
    )

    # Optional pre-computed Segmentation inputs (auto-derived from the 35 canonical columns if None)
    monthly_transactions: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    monthly_net_spending: Optional[float] = Field(default=None, ge=0.0, le=50000.0)
    monthly_app_logins: Optional[float] = Field(default=None, ge=0.0, le=200.0)
    digital_share: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    transaction_trend: Optional[float] = Field(default=None, ge=-200.0, le=200.0)

    @field_validator("*", mode="before")
    @classmethod
    def _reject_non_finite_floats(cls, v: Any) -> Any:
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            raise ValueError("Numeric fields must be finite (NaN/Inf not allowed; use null for structural NULLs).")
        return v


class PredictResponse(BaseModel):
    customer_id: Optional[int] = None
    churn_probability: float
    predicted_churn: int
    decision_threshold: float
    risk_tier: str
    segment_id: int
    persona_name: str
    persona_description: str
    recommended_action: str
    top_risk_factors: list[str]
    model_version: str


class BatchPredictRequest(BaseModel):
    customers: list[CustomerFeatures] = Field(..., min_length=1, max_length=500)


class SegmentBatchSummary(BaseModel):
    segment_id: int
    persona_name: str
    customer_count: int
    avg_churn_probability: float
    predicted_churn_rate: float
    high_risk_count: int


class BatchPredictResponse(BaseModel):
    count: int
    predictions: list[PredictResponse]
    segment_summary: list[SegmentBatchSummary]


class HealthResponse(BaseModel):
    status: str
    stage: str
    model_version: str
    selected_model: str
    segmentation_model: str
    integration_mode: str
    decision_threshold: float
    baseline_metrics: dict[str, Any]
    live_predictions_logged: int
    monitoring_runs_count: int
