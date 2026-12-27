"""Run python -m src.segmentation.benchmark from the repository root."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.preprocessing import StandardScaler

from .features import ALL_FEATURES as FEATURES, load_clean
from .train import pipeline

BASE = ["balance", "estimated_salary", "age", "products_number", "credit_score"]
SETS = {"Kaggle": BASE, "Original": FEATURES, "Hybrid": BASE + FEATURES,
        "RFM": FEATURES[:3], "Selected": FEATURES[:4] + FEATURES[5:]}


def benchmark(data):
    rows = []
    assignments = {}
    behavior = pd.DataFrame(pipeline(3, features=FEATURES)[:-1].fit_transform(data[FEATURES]),
                            columns=FEATURES, index=data.index)
    base = pd.DataFrame(StandardScaler().fit_transform(data[BASE]),
                        columns=BASE, index=data.index)
    inputs = pd.concat([base, behavior], axis=1)

    def measure(name, estimator):
        z = inputs[SETS[name]].to_numpy()
        labels = estimator.fit_predict(z)
        agreement = []
        for seed in (43, 44, 45):
            idx = np.random.default_rng(seed).choice(len(z), int(.8 * len(z)), replace=False)
            agreement.append(adjusted_rand_score(labels[idx], estimator.fit_predict(z[idx])))
        groups = data[FEATURES].groupby(labels)
        if isinstance(estimator, KMeans):
            assignments[name] = labels
        rows.append(dict(features=name, method=type(estimator).__name__,
                         silhouette=silhouette_score(z, labels),
                         davies_bouldin=davies_bouldin_score(z, labels),
                         calinski_harabasz=calinski_harabasz_score(z, labels),
                         stability=np.mean(agreement),
                         smallest_share=groups.size().min() / len(z)))
        print(name, rows[-1], flush=True)
        print(groups.median().round(2).to_numpy(), flush=True)

    for name in SETS:
        measure(name, KMeans(n_clusters=3, random_state=42, n_init=20))
    best = max(rows, key=lambda row: row["silhouette"])
    measure(best["features"], AgglomerativeClustering(n_clusters=3, linkage="ward"))
    result = pd.DataFrame(rows)
    assert len(result) == 6 and np.isfinite(result.iloc[:, 2:]).all().all()
    # Align both behavioral partitions by persona, independent of K-Means numbering.
    for name in ("Original", "Selected"):
        medians = data.groupby(assignments[name])[["recency_days", "monthly_transactions"]].median()
        order = medians.idxmax().tolist()
        assert len(set(order)) == 2
        order.extend(sorted(set(range(3)) - set(order)))
        assignments[name] = np.argsort(order)[assignments[name]]
    labels = pd.DataFrame(assignments, index=data.index)
    return result, labels


if __name__ == "__main__":
    results, labels = benchmark(load_clean()[BASE + FEATURES])
    for name in ("Selected", "RFM"):
        print(pd.crosstab(labels.Original, labels[name]))
        print("ARI", adjusted_rand_score(labels.Original, labels[name]))
    print("Aligned matches", (labels.Original == labels.Selected).sum())
    results.to_csv(Path("notebooks/04_segmentation/benchmark.csv"), index=False, float_format="%.6f")
