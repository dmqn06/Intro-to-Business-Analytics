"""Manifest-driven inference service for LightGBM Churn Prediction & K-Means Segmentation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]


def get_models_dir() -> Path:
    env_dir = os.getenv("MODELS_DIR")
    return Path(env_dir) if env_dir else (REPO_ROOT / "models")


def _describe_churn_estimator(pipeline: Any, manifest: dict[str, Any]) -> str:
    explicit = manifest.get("churn_config", {}).get("selected_model")
    if explicit:
        return str(explicit)
    try:
        final_step = pipeline.steps[-1][1]
        inner = getattr(final_step, "estimator_", getattr(final_step, "estimator", final_step))
        return f"{type(inner).__name__} (Pipeline)"
    except Exception:
        return "ClassificationPipeline"


def _describe_segmentation_estimator(pipeline: Any, manifest: dict[str, Any]) -> str:
    try:
        final_step = pipeline.steps[-1][1]
        k = getattr(final_step, "n_clusters", len(manifest.get("segments", {})))
        return f"{type(final_step).__name__} (k={k})"
    except Exception:
        return f"ClusteringPipeline (k={len(manifest.get('segments', {}))})"


class BankAnalyticsModelService:
    """Loads manifest, churn pipeline, segmentation pipeline, reference data, and lookup catalog."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or get_models_dir()
        manifest_path = self.models_dir / "model_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Model manifest not found at {manifest_path}")

        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        art = self.manifest["artifacts"]

        self.churn_pipeline = joblib.load(self.models_dir / art["churn_model_path"])
        self.segmentation_pipeline = joblib.load(self.models_dir / art["segmentation_model_path"])
        self.sample_customers_df = pd.read_csv(self.models_dir / art["sample_customers_path"])
        self.reference_df = pd.read_parquet(self.models_dir / art["reference_data_path"])

        self.feature_specs_by_name: dict[str, dict[str, Any]] = {
            f["name"]: f for f in self.manifest["features"]
        }
        self.churn_feature_names: list[str] = [
            f["name"] for f in self.manifest["features"] if "churn" in f.get("used_by", [])
        ]
        self.seg_input_cols: list[str] = [
            f["name"] for f in self.manifest["features"] if "segmentation" in f.get("used_by", [])
        ]
        self.decision_threshold: float = float(self.manifest["churn_config"]["decision_threshold"])
        self.risk_tiers: list[dict[str, Any]] = self.manifest["churn_config"]["risk_tiers"]
        self.integration_mode: str = str(self.manifest.get("integration_mode", "independent"))
        self.selected_model: str = _describe_churn_estimator(self.churn_pipeline, self.manifest)
        self.segmentation_model: str = _describe_segmentation_estimator(self.segmentation_pipeline, self.manifest)

    def classify_risk_tier(self, prob: float) -> str:
        for tier in self.risk_tiers:
            if prob <= float(tier["max_prob"]):
                return str(tier["name"])
        return str(self.risk_tiers[-1]["name"])

    def _build_churn_frame(self, records: list[dict[str, Any]]) -> pd.DataFrame:
        """Prepare exact 35-column DataFrame expected by models/churn_pipeline.joblib."""
        raw_df = pd.DataFrame(records)
        out = pd.DataFrame(index=raw_df.index)
        for col in self.churn_feature_names:
            spec = self.feature_specs_by_name[col]
            if col in raw_df.columns:
                series = raw_df[col]
            else:
                series = pd.Series([spec.get("default")] * len(raw_df), index=raw_df.index)

            if spec["dtype"] in ("int", "float"):
                series = pd.to_numeric(series, errors="coerce")
                # Preserve structural NULLs when required=False; fill missing required numerics with default
                if spec.get("required", True) and series.isna().any():
                    series = series.fillna(float(spec.get("default", 0.0)))
            else:
                default_cat = str(spec.get("default", "Unknown"))
                series = series.where(series.notna(), default_cat).astype(str)
            out[col] = series
        return out

    def _build_segmentation_frame(
        self,
        churn_df: pd.DataFrame,
        records: list[dict[str, Any]],
    ) -> pd.DataFrame:
        """Prepare exact 6-column DataFrame expected by models/segmentation_pipeline.joblib.

        Uses the verified mathematical equivalence from `src/segmentation/test_segmentation.py`
        (`test_clean_contract`) so any 35-column bank_churn_clean payload or What-If edit
        automatically computes consistent behavioral segmentation features.
        """
        raw_df = pd.DataFrame(records)
        months = pd.to_numeric(churn_df["eligible_months_2025"], errors="coerce").fillna(12.0).clip(lower=1.0)
        tx_12m = pd.to_numeric(churn_df["tx_count_12m"], errors="coerce").fillna(0.0).clip(lower=0.0)
        tx_q4 = pd.to_numeric(churn_df["tx_count_q4"], errors="coerce").fillna(0.0).clip(lower=0.0)
        tx_q1q3 = pd.to_numeric(churn_df["tx_count_q1q3"], errors="coerce").fillna(0.0).clip(lower=0.0)
        net_spend = pd.to_numeric(churn_df["net_spending"], errors="coerce").fillna(0.0).clip(lower=0.0)
        app_12m = pd.to_numeric(churn_df["app_logins_12m"], errors="coerce").fillna(0.0).clip(lower=0.0)
        mob_share = pd.to_numeric(churn_df["mobile_app_tx_share"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
        web_share = pd.to_numeric(churn_df["internet_banking_tx_share"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
        recency = pd.to_numeric(churn_df["recency_days"], errors="coerce").fillna(0.0).clip(0.0, 365.0)

        prior_months = (months - 3.0).clip(lower=1.0)
        raw_trend = (tx_q4 / 3.0) - (tx_q1q3 / prior_months)
        derived: dict[str, pd.Series] = {
            "recency_days": recency,
            "monthly_transactions": (tx_12m / months).clip(lower=0.0),
            "monthly_net_spending": (net_spend / months).clip(lower=0.0),
            "monthly_app_logins": (app_12m / months).clip(0.0, 200.0),
            "digital_share": (mob_share + web_share).clip(0.0, 1.0),
            "transaction_trend": raw_trend.where(months > 3.0, 0.0),
        }

        seg_df = pd.DataFrame(index=churn_df.index)
        for col in self.seg_input_cols:
            # Allow explicit non-null override if caller intentionally supplied segmentation columns
            if col in raw_df.columns and col != "recency_days":
                explicit = pd.to_numeric(raw_df[col], errors="coerce")
                seg_df[col] = explicit.where(explicit.notna(), derived[col])
            else:
                seg_df[col] = derived[col]
        return seg_df[self.seg_input_cols]

    def explain_customer_risk_factors(self, rec: dict[str, Any]) -> list[str]:
        """Return concise, bank-staff-friendly risk or protective drivers aligned with v1.0-clean columns."""
        drivers: list[str] = []
        age = float(rec.get("age", 37) or 37)
        active = int(rec.get("active_member", 1) if rec.get("active_member") is not None else 1)
        prods = int(rec.get("products_number", 1) or 1)
        country = str(rec.get("country", ""))
        balance = float(rec.get("balance", 0.0) or 0.0)
        tx_12m = float(rec.get("tx_count_12m", 0.0) or 0.0)
        tx_q4 = float(rec.get("tx_count_q4", 0.0) or 0.0)
        logins_12m = float(rec.get("app_logins_12m", 0.0) or 0.0)
        logins_q4 = float(rec.get("app_logins_q4", 0.0) or 0.0)
        recency = float(rec.get("recency_days", 0.0) or 0.0)
        dev_os = str(rec.get("device_os", ""))
        open_or_esc = int(rec.get("open_or_escalated_tickets_12m", 0) or 0)
        tickets_12m = int(rec.get("ticket_count_12m", 0) or 0)

        if active == 0 and age >= 45:
            drivers.append(f"High-risk cohort: Inactive member aged {int(age)} (elevated historical churn cohort).")
        if prods >= 3:
            drivers.append(f"Multi-product friction flag: holds {prods} bank products (sharply elevated churn risk).")
        if country == "Germany":
            drivers.append("High-churn market: Germany portfolio exhibits roughly 2x churn rate vs France/Spain.")
        if tx_12m > 0 and (tx_q4 / (tx_12m + 1.0)) < 0.18:
            drivers.append(f"Q4 transaction slowdown: only {int(tx_q4)} of {int(tx_12m)} annual transactions occurred in Q4.")
        if logins_12m > 0 and (logins_q4 / (logins_12m + 1.0)) < 0.18:
            drivers.append(f"Q4 mobile login drop: only {int(logins_q4)} of {int(logins_12m)} annual logins occurred in Q4.")
        if recency >= 30.0:
            drivers.append(f"Extended inactivity gap: {recency:.0f} days since last non-refund transaction.")
        if dev_os == "Web Only":
            drivers.append("Web-Only platform: zero mobile app adoption (higher digital disengagement exposure).")
        if open_or_esc > 0:
            drivers.append(f"Service friction: {open_or_esc} open/escalated support ticket(s) out of {tickets_12m} total in 2025.")
        if balance >= 100000.0:
            drivers.append(f"High deposit exposure: EUR {balance:,.0f} balance at risk if account churns.")

        if not drivers:
            if active == 1 and prods == 2:
                drivers.append("Protective profile: Active member holding the stable 2-product bundle.")
            if logins_q4 >= 18 and recency <= 10:
                drivers.append("Strong digital engagement: consistent Q4 app logins and recent transaction activity.")
            if not drivers:
                drivers.append("Balanced profile with no acute demographic or Q4 disengagement warnings.")

        return drivers[:5]

    def _compute_treeshap_drivers(
        self,
        X_churn: pd.DataFrame,
    ) -> list[list[str]] | None:
        """Compute exact grouped LightGBM TreeSHAP contributions via `pred_contrib=True`.

        Groups one-hot encoded and derived feature transforms by business concept using
        Shapley additivity so bank staff see exact, human-readable model attributions
        without requiring an external `shap` dependency.
        """
        try:
            clf_step = self.churn_pipeline.steps[-1][1]
            inner_est = getattr(clf_step, "estimator_", getattr(clf_step, "estimator", clf_step))
            booster = getattr(inner_est, "booster_", None)
            if booster is None:
                return None

            X_trans = self.churn_pipeline[:-1].transform(X_churn)
            feat_names = list(self.churn_pipeline.named_steps["preprocessor"].get_feature_names_out())
            contrib_matrix = booster.predict(X_trans, pred_contrib=True)
            if contrib_matrix.ndim != 2 or contrib_matrix.shape[1] != len(feat_names) + 1:
                return None
        except Exception:
            return None

        def _group_key(fname: str) -> str:
            if fname.startswith("country_"):
                return "country"
            if fname.startswith("gender_"):
                return "gender"
            if fname.startswith("device_os_") or fname == "is_web_only":
                return "device_os"
            if fname in {"age", "age_midlife_distance"}:
                return "age"
            if fname in {"products_number", "is_single_product", "is_high_product_risk"}:
                return "products_number"
            if fname in {"active_member", "is_inactive_older", "age_x_inactive"}:
                return "active_member"
            if fname in {"balance", "log_balance", "is_zero_balance"}:
                return "balance"
            if fname in {"recency_days", "log_recency"}:
                return "recency_days"
            if fname in {"net_spending", "log_net_spending", "net_spend_monthly", "net_spend_per_tx"}:
                return "net_spending"
            if fname in {"tx_count_q4", "tx_q4_monthly_rate", "tx_q1q3_monthly_rate", "tx_q4_share", "tx_trend_ratio", "tx_trend_diff"}:
                return "tx_trend"
            if fname in {"app_logins_q4", "login_q4_monthly_rate", "login_q1q3_monthly_rate", "login_q4_share", "login_trend_ratio", "login_trend_diff", "avg_session_duration_sec_mean", "has_mobile_session"}:
                return "login_trend"
            if fname in {"mobile_app_tx_share", "internet_banking_tx_share", "atm_tx_share", "branch_tx_share", "digital_tx_share"}:
                return "channel_mix"
            if fname in {"ticket_count_12m", "open_or_escalated_tickets_12m", "ticket_escalation_rate", "tickets_per_month", "avg_resolution_hours", "has_closed_ticket"}:
                return "support_friction"
            if fname in {"total_refund_amount", "refund_count_12m", "refund_rate"}:
                return "refunds"
            if fname in {"failed_logins_12m", "failed_login_rate"}:
                return "failed_logins"
            return fname

        def _format_group_label(group: str, rec: dict[str, Any]) -> str:
            active_str = "Active" if int(rec.get("active_member", 1) or 0) == 1 else "Inactive"
            labels = {
                "country": f"Market ({rec.get('country', 'N/A')})",
                "gender": f"Gender ({rec.get('gender', 'N/A')})",
                "device_os": f"Device platform ({rec.get('device_os', 'Unknown')})",
                "age": f"Customer age ({int(rec.get('age', 0) or 0)} yrs)",
                "products_number": f"Product holding ({int(rec.get('products_number', 1) or 1)} products)",
                "active_member": f"Membership activity ({active_str}, age {int(rec.get('age', 0) or 0)})",
                "balance": f"Account balance (EUR {float(rec.get('balance', 0.0) or 0.0):,.0f})",
                "recency_days": f"Transaction recency ({float(rec.get('recency_days', 0.0) or 0.0):.0f} days)",
                "net_spending": f"Net purchase spending (EUR {float(rec.get('net_spending', 0.0) or 0.0):,.0f})",
                "tx_trend": f"Q4 transaction trend ({int(rec.get('tx_count_q4', 0) or 0)}/{int(rec.get('tx_count_12m', 0) or 0)} tx)",
                "login_trend": f"Q4 mobile login trend ({int(rec.get('app_logins_q4', 0) or 0)}/{int(rec.get('app_logins_12m', 0) or 0)} logins)",
                "channel_mix": f"Digital channel mix ({float(rec.get('mobile_app_tx_share', 0.0) or 0.0)*100:.0f}% mobile app)",
                "support_friction": f"Support ticket friction ({int(rec.get('open_or_escalated_tickets_12m', 0) or 0)} open/escalated of {int(rec.get('ticket_count_12m', 0) or 0)})",
                "refunds": f"Refund activity ({int(rec.get('refund_count_12m', 0) or 0)} refunds)",
                "failed_logins": f"Failed mobile logins ({int(rec.get('failed_logins_12m', 0) or 0)} in 2025)",
                "age_x_products": f"Age x product interaction ({int(rec.get('age', 0) or 0)} yrs, {int(rec.get('products_number', 1) or 1)} products)",
                "balance_per_product": "Balance per product",
                "balance_to_salary_ratio": "Balance-to-salary ratio",
                "deposit_to_spend_ratio": "Deposit-to-spending ratio",
                "total_deposit_inflow": f"Deposit inflow (EUR {float(rec.get('total_deposit_inflow', 0.0) or 0.0):,.0f})",
                "credit_score": f"Credit score ({int(rec.get('credit_score', 0) or 0)})",
                "tenure": f"Account tenure ({int(rec.get('tenure', 0) or 0)} yrs)",
                "tenure_to_age_ratio": "Tenure-to-age ratio",
                "estimated_salary": f"Estimated salary (EUR {float(rec.get('estimated_salary', 0.0) or 0.0):,.0f})",
                "credit_card": "Credit card ownership",
                "eligible_months_2025": f"Observable months ({int(rec.get('eligible_months_2025', 12) or 12)} mo)",
            }
            return labels.get(group, group.replace("_", " ").capitalize())

        all_drivers: list[list[str]] = []
        for idx in range(len(X_churn)):
            rec = X_churn.iloc[idx].to_dict()
            grouped: dict[str, float] = {}
            for fname, val in zip(feat_names, contrib_matrix[idx, :-1]):
                g = _group_key(fname)
                grouped[g] = grouped.get(g, 0.0) + float(val)

            ranked = sorted(grouped.items(), key=lambda kv: abs(kv[1]), reverse=True)
            row_drivers: list[str] = []
            for group, delta in ranked:
                if abs(delta) < 0.03:
                    continue
                direction = "Increases risk" if delta > 0 else "Reduces risk"
                sign = "+" if delta > 0 else ""
                row_drivers.append(f"{direction} ({sign}{delta:.2f} log-odds): {_format_group_label(group, rec)}")
                if len(row_drivers) >= 5:
                    break
            if not row_drivers:
                row_drivers = self.explain_customer_risk_factors(rec)
            all_drivers.append(row_drivers)
        return all_drivers

    def predict_records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run both K-Means segmentation and LightGBM churn pipelines on 1..N customer dicts."""
        X_churn = self._build_churn_frame(records)
        X_seg = self._build_segmentation_frame(X_churn, records)

        seg_ids = self.segmentation_pipeline.predict(X_seg).astype(int)

        if self.integration_mode == "segment_as_feature":
            X_churn = X_churn.copy()
            X_churn["segment_id"] = seg_ids.astype(str)

        probs = self.churn_pipeline.predict_proba(X_churn)[:, 1]
        preds = (probs >= self.decision_threshold).astype(int)
        shap_drivers = self._compute_treeshap_drivers(X_churn)

        results: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            prob = round(float(np.clip(probs[idx], 0.0, 1.0)), 4)
            pred = int(preds[idx])
            seg_id = int(seg_ids[idx])
            seg_info = self.manifest["segments"][str(seg_id)]
            enriched_rec = X_churn.iloc[idx].to_dict()
            drivers = shap_drivers[idx] if shap_drivers is not None else self.explain_customer_risk_factors(enriched_rec)
            results.append(
                {
                    "customer_id": rec.get("customer_id"),
                    "churn_probability": prob,
                    "predicted_churn": pred,
                    "decision_threshold": self.decision_threshold,
                    "risk_tier": self.classify_risk_tier(prob),
                    "segment_id": seg_id,
                    "persona_name": seg_info["persona_name"],
                    "persona_description": seg_info["description"],
                    "recommended_action": seg_info["recommended_action"],
                    "top_risk_factors": drivers,
                    "model_version": str(self.manifest["model_version"]),
                }
            )
        return results

    def summarize_batch_by_segment(self, predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Aggregate batch predictions by customer persona for portfolio churn reporting."""
        if not predictions:
            return []
        df = pd.DataFrame(predictions)
        summary: list[dict[str, Any]] = []
        for seg_id, grp in df.groupby("segment_id", sort=True):
            seg_info = self.manifest["segments"][str(int(seg_id))]
            summary.append(
                {
                    "segment_id": int(seg_id),
                    "persona_name": seg_info["persona_name"],
                    "customer_count": int(len(grp)),
                    "avg_churn_probability": round(float(grp["churn_probability"].mean()), 4),
                    "predicted_churn_rate": round(float(grp["predicted_churn"].mean()), 4),
                    "high_risk_count": int((grp["risk_tier"] == "High").sum()),
                }
            )
        return summary

    def get_sample_customers(
        self,
        customer_id: int | None = None,
        country: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        df = self.sample_customers_df.copy()
        if customer_id is not None:
            df = df.loc[df["customer_id"] == int(customer_id)]
        if country:
            df = df.loc[df["country"].str.lower() == country.strip().lower()]
        df = df.head(max(1, min(limit, 500)))
        return json.loads(df.to_json(orient="records"))
