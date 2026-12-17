"""Edge-case tests for data preprocessing and model pipeline guards."""

from pathlib import Path
import numpy as np
import pytest

from src.data import ALL_COLUMNS, clean_missing_values, get_train_test_split, load_raw_data, summarize_dataset
from src.model import (
    build_pipeline,
    evaluate_pipeline,
    get_pipeline_components,
    load_pipeline,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline


def test_clean_missing_values_respects_empty_column_list():
    df = load_raw_data()
    unchanged = clean_missing_values(df, zero_replace_cols=[])
    for col in ALL_COLUMNS:
        assert unchanged[col].isna().sum() == 0


def test_get_train_test_split_rejects_invalid_inputs():
    df = load_raw_data()
    with pytest.raises(ValueError, match="test_size must be between 0 and 1"):
        get_train_test_split(df, test_size=1.2)

    incomplete = df.drop(columns=["Glucose"])
    with pytest.raises(ValueError, match="missing required columns"):
        get_train_test_split(incomplete)


def test_evaluate_pipeline_handles_single_class_target():
    X_train, X_test, y_train, _ = get_train_test_split(test_size=0.2, random_state=42)
    pipeline = build_pipeline(n_estimators=10, random_state=42)
    pipeline.fit(X_train, y_train)

    single_class_y = np.zeros(len(X_test), dtype=int)
    metrics = evaluate_pipeline(pipeline, X_test, single_class_y)
    assert metrics["roc_auc"] is None
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_load_pipeline_missing_and_component_validation(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_pipeline(tmp_path / "does_not_exist.joblib")

    incomplete_pipe = Pipeline([("classifier", RandomForestClassifier(n_estimators=5))])
    with pytest.raises(KeyError, match="imputer"):
        get_pipeline_components(incomplete_pipe)


def test_summarize_dataset_counts_missing_and_positive_rate():
    raw = load_raw_data()
    raw_summary = summarize_dataset(raw)
    assert raw_summary["rows"] == 768
    assert 0.0 < raw_summary["positive_rate"] < 1.0
    assert raw_summary["missing_counts"]["Glucose"] == 0

    cleaned = clean_missing_values(raw)
    clean_summary = summarize_dataset(cleaned)
    assert clean_summary["missing_counts"]["Glucose"] > 0
    assert summarize_dataset(raw.iloc[0:0])["positive_rate"] == 0.0
