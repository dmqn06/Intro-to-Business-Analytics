import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)

from .train import pipeline


def compare(x, candidates=range(2, 11)):
    rows = []
    for k in candidates:
        model = pipeline(k).fit(x)
        z = model[:-1].transform(x)
        labels = model[-1].labels_
        if len(np.unique(labels)) != k:
            continue
        stability = [adjusted_rand_score(labels, pipeline(k, seed).fit_predict(x))
                     for seed in (43, 44, 45)]
        rows.append(dict(k=k, inertia=model[-1].inertia_,
                         silhouette=silhouette_score(z, labels, sample_size=min(len(x), 3000),
                                                     random_state=42),
                         davies_bouldin=davies_bouldin_score(z, labels),
                         calinski_harabasz=calinski_harabasz_score(z, labels),
                         stability=np.mean(stability),
                         smallest_share=np.bincount(labels).min() / len(x)))
    return pd.DataFrame(rows).set_index("k")


def plot_clusters(model, x):
    pca = PCA(n_components=2)
    points = pca.fit_transform(model[:-1].transform(x))
    plt.scatter(*points.T, c=model.predict(x), cmap="tab10", alpha=.5, s=8)
    plt.colorbar(label="Segment", ticks=range(model[-1].n_clusters))
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(f"Behavioral segments ({pca.explained_variance_ratio_.sum():.0%} variance)")
    plt.show()
