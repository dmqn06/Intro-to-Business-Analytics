import numpy as np
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .features import FEATURES


def pipeline(k, seed=42, features=FEATURES):
    split = features.index("digital_share")
    transforms = ColumnTransformer([
        ("volume", FunctionTransformer(np.log1p), features[:split]),
        ("relative", "passthrough", features[split:]),
    ])
    return make_pipeline(transforms, SimpleImputer(strategy="median"), StandardScaler(),
                         KMeans(n_clusters=k, n_init=20, random_state=seed))
