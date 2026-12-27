import json
from pathlib import Path

import joblib

from .features import FEATURES


BOUNDS = {
    "recency_days": {"min": 0.0, "max": 365.0},
    "monthly_transactions": {"min": 0.0},
    "monthly_net_spending": {"min": 0.0},
    "monthly_app_logins": {"min": 0.0, "max": 200.0},
    "digital_share": {"min": 0.0, "max": 1.0},
    "transaction_trend": {},
}


def export(model, customers, personas, folder=Path("models")):
    target = folder / "model_manifest.json"
    source = target if target.exists() else folder / "model_manifest.template.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    fields = ["persona_name", "description", "recommended_action"]
    if set(personas) != {str(i) for i in range(model[-1].n_clusters)} or any(
            not persona.get(key, "").strip() for persona in personas.values() for key in fields):
        raise ValueError("Provide a complete persona for every segment")
    features = []
    for item in manifest["features"]:
        if "churn" in item["used_by"] and item["name"] != "example_monthly_tx_count_replace_me":
            item["used_by"] = ["churn"]
            features.append(item)
    for name in FEATURES:
        existing = next((f for f in features if f["name"] == name), None)
        if existing:
            existing.pop("min", None)
            existing.pop("max", None)
            existing.update(BOUNDS[name])
            existing["used_by"].append("segmentation")
            continue
        values = customers[name]
        features.append(dict(name=name, label=name.replace("_", " ").title(),
                             dtype="float", role="synthetic", required=True,
                             **BOUNDS[name],
                             default=float(values.median()), used_by=["segmentation"]))
    manifest.update(features=features, segments=personas, integration_mode="independent")
    if manifest["stage"] == "template":
        manifest["stage"] = "segmentation"
    sample = customers[[f["name"] for f in features]].sample(frac=1, random_state=42)
    labels = model.predict(sample[FEATURES])
    first = sample.groupby(labels).head(1)
    if len(first) != len(personas):
        raise ValueError("Incomplete segment coverage")
    sample = sample.loc[first.index.append(sample.index[~sample.index.isin(first.index)])[:150]]
    paths = manifest["artifacts"]
    joblib.dump(model, folder / paths["segmentation_model_path"])
    sample.to_csv(folder / paths["sample_customers_path"])
    target.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
