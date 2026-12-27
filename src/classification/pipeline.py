"""Pipeline builders and joblib-safe threshold-aware classifier wrapper."""

from __future__ import annotations

from typing import Any

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.pipeline import Pipeline

from src.classification.config import RANDOM_STATE
from src.classification.features import ChurnFeatureEngineer, ColumnSelector, build_preprocessor


class ThresholdClassifier(ClassifierMixin, BaseEstimator):
    """Wraps a probabilistic binary classifier with a tuned decision threshold.

    Ensures ``pipeline.predict(df)`` produces the exact same labels as applying
    ``decision_threshold`` from ``models/model_manifest.json`` to
    ``pipeline.predict_proba(df)[:, 1]``.

    Note: ``ClassifierMixin`` precedes ``BaseEstimator`` so scikit-learn 1.6+
    ``__sklearn_tags__`` correctly identifies this wrapper (and the enclosing
    ``Pipeline``) as a classifier for scorers such as ``permutation_importance``.
    """

    _estimator_type = "classifier"

    def __init__(self, estimator: BaseEstimator, threshold: float = 0.5) -> None:
        self.estimator = estimator
        self.threshold = threshold

    def fit(self, X: Any, y: Any) -> "ThresholdClassifier":
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        self.classes_ = getattr(self.estimator_, "classes_", np.array([0, 1]))
        if hasattr(self.estimator_, "feature_importances_"):
            self.feature_importances_ = self.estimator_.feature_importances_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.estimator_.predict_proba(X)

    def predict(self, X: Any) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= float(self.threshold)).astype(int)


def build_full_pipeline(
    estimator: BaseEstimator,
    selected_features: list[str],
    scale_numeric: bool = False,
    use_smote: bool = False,
    enable_engineering: bool = True,
    threshold: float | None = None,
    random_state: int = RANDOM_STATE,
) -> Pipeline | ImbPipeline:
    """Build an end-to-end Pipeline accepting raw bank_churn_clean feature columns.

    When ``use_smote=True``, returns an ``imblearn.pipeline.Pipeline`` with SMOTE
    placed strictly after preprocessing so resampling happens only inside training
    folds and is automatically skipped during ``.predict()`` / ``.predict_proba()``.
    """
    final_clf: BaseEstimator = (
        ThresholdClassifier(estimator=estimator, threshold=threshold)
        if threshold is not None
        else estimator
    )

    steps: list[tuple[str, Any]] = [
        ("engineer", ChurnFeatureEngineer(enable_engineering=enable_engineering)),
        ("select", ColumnSelector(columns=list(selected_features))),
        ("preprocessor", build_preprocessor(selected_features, scale_numeric=scale_numeric)),
    ]

    if use_smote:
        steps.append(("smote", SMOTE(random_state=random_state)))
        steps.append(("classifier", final_clf))
        return ImbPipeline(steps=steps)

    steps.append(("classifier", final_clf))
    return Pipeline(steps=steps)
