"""Validation tests for SHAP, LIME, PatientExplainer, and alignment invariants."""

import numpy as np
import pytest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.data import FEATURE_NAMES, get_train_test_split
from src.explainers.lime_engine import LIMETabularEngine
from src.explainers.patient_explainer import PatientExplainer
from src.explainers.shap_engine import TreeSHAPEngine
from src.explainers.visualization import find_most_uncertain_patient
from src.model import build_pipeline


def test_tree_shap_engine_validates_pipeline_steps_and_1d_input():
    bad_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    with pytest.raises(KeyError, match="classifier"):
        TreeSHAPEngine(bad_pipeline)

    X_train, X_test, y_train, _ = get_train_test_split(test_size=0.2, random_state=42)
    pipeline = build_pipeline(n_estimators=10, random_state=42)
    pipeline.fit(X_train, y_train)

    engine = TreeSHAPEngine(pipeline, feature_names=FEATURE_NAMES)
    prepared = engine.prepare_data(X_test[0])
    assert prepared.shape == (1, len(FEATURE_NAMES))


def test_lime_engine_rejects_nan_and_empty_training_data():
    with pytest.raises(ValueError, match="non-empty 2D"):
        LIMETabularEngine(np.empty((0, len(FEATURE_NAMES))))

    with_nans = np.ones((10, len(FEATURE_NAMES)), dtype=float)
    with_nans[0, 1] = np.nan
    with pytest.raises(ValueError, match="must be imputed"):
        LIMETabularEngine(with_nans)


def test_find_most_uncertain_patient_validation():
    X_train, X_test, y_train, _ = get_train_test_split(test_size=0.2, random_state=42)
    pipeline = build_pipeline(n_estimators=10, random_state=42)
    pipeline.fit(X_train, y_train)

    with pytest.raises(ValueError, match="top_k must be positive"):
        find_most_uncertain_patient(pipeline, X_test, top_k=0)

    with pytest.raises(ValueError, match="must not be empty"):
        find_most_uncertain_patient(pipeline, np.empty((0, len(FEATURE_NAMES))))


def test_patient_explainer_raw_shap_values_preserve_feature_order():
    X_train, X_test, y_train, _ = get_train_test_split(test_size=0.2, random_state=42)
    pipeline = build_pipeline(n_estimators=15, random_state=42)
    pipeline.fit(X_train, y_train)
    X_train_imp = pipeline.named_steps["imputer"].transform(X_train)

    explainer = PatientExplainer(pipeline, X_train_imp, feature_names=FEATURE_NAMES, random_state=42)
    report = explainer.explain_patient(X_test[0], num_features=8, num_samples=80)

    raw_vec = report["_raw_shap_values"]
    assert raw_vec.shape == (len(FEATURE_NAMES),)
    by_name = {item["feature"]: item["shap_value"] for item in report["shap_attributions"]}
    for idx, feat in enumerate(FEATURE_NAMES):
        assert raw_vec[idx] == pytest.approx(by_name[feat])
