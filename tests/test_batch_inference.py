"""Tests for registry-based batch inference."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from mlflow.models import infer_signature

inference = importlib.import_module("src.03_batch_inference")


def test_default_history_paths() -> None:
    root = Path("data")

    assert inference.default_history_paths(root / "raw_T1_prod_normal.parquet") == [
        root / "raw_T0_train.parquet",
    ]

    assert inference.default_history_paths(root / "raw_T2_prod_drift.parquet") == [
        root / "raw_T0_train.parquet",
        root / "raw_T1_prod_normal.parquet",
    ]

    assert inference.default_history_paths(root / "custom.parquet") == []


def test_read_batch(tmp_path) -> None:
    path = tmp_path / "input.parquet"

    data = pd.DataFrame(
        {
            "emp_id": ["EMP_1", "EMP_2"],
            "event_timestamp": pd.to_datetime(["2026-07-01", "2026-07-02"]),
            "daily_hours": [8.0, 9.0],
            "is_weekend_work": [0, 0],
            "billable_ratio": [0.8, 0.9],
            "enps_score": [7.0, np.nan],
        }
    )

    data.to_parquet(path, index=False)

    result = inference.read_batch(path)

    assert len(result) == 2
    assert str(result["event_timestamp"].dt.tz) == "UTC"
    assert result["enps_score"].isna().sum() == 1


def test_duplicate_batch_rejected(tmp_path) -> None:
    path = tmp_path / "duplicate.parquet"

    data = pd.DataFrame(
        {
            "emp_id": ["EMP_1", "EMP_1"],
            "event_timestamp": pd.to_datetime(["2026-07-01", "2026-07-01"]),
            "daily_hours": [8.0, 9.0],
            "is_weekend_work": [0, 0],
            "billable_ratio": [0.8, 0.9],
        }
    )

    data.to_parquet(path, index=False)

    with pytest.raises(ValueError, match="Duplicate"):
        inference.read_batch(path)


def test_model_signature_alignment() -> None:
    example = pd.DataFrame(
        {
            "department": ["IT", "Finance"],
            "enps_score": [7.0, 8.0],
            "daily_hours": [8.0, 9.0],
        }
    )

    signature = infer_signature(example)

    data = pd.DataFrame(
        {
            "daily_hours": [9, 10],
            "enps_score": [np.nan, 7.0],
            "department": ["New department", "IT"],
            "emp_id": ["EMP_1", "EMP_2"],
        }
    )

    result = inference.prepare_model_inputs(
        data,
        signature,
    )

    assert list(result.columns) == list(example.columns)

    assert str(result["daily_hours"].dtype) == "float64"
    assert result["enps_score"].isna().sum() == 1
    assert "emp_id" not in result.columns


def test_missing_model_feature_rejected() -> None:
    signature = infer_signature(pd.DataFrame({"daily_hours": [8.0]}))

    with pytest.raises(ValueError, match="Missing model features"):
        inference.prepare_model_inputs(
            pd.DataFrame({"enps_score": [7.0]}),
            signature,
        )


def test_resolve_champion_alias(monkeypatch) -> None:
    client = Mock()

    client.get_model_version_by_alias.return_value = SimpleNamespace(version="3")

    monkeypatch.setattr(
        inference,
        "MlflowClient",
        lambda: client,
    )

    result = inference.resolve_model_uri("models:/employee_churn@champion")

    assert result == (
        "models:/employee_churn/3",
        "employee_churn",
        "3",
    )

    client.get_model_version_by_alias.assert_called_once_with(
        "employee_churn",
        "champion",
    )


def test_resolve_explicit_version(monkeypatch) -> None:
    client = Mock()

    client.get_model_version.return_value = SimpleNamespace(version="2")

    monkeypatch.setattr(
        inference,
        "MlflowClient",
        lambda: client,
    )

    assert inference.resolve_model_uri("models:/employee_churn/2") == (
        "models:/employee_churn/2",
        "employee_churn",
        "2",
    )


def test_score_batch_uses_model_predictions() -> None:
    model = Mock()

    model.classes_ = np.array([1, 0])

    model.predict_proba.return_value = np.array(
        [
            [0.20, 0.80],
            [0.10, 0.90],
        ]
    )

    model.predict.return_value = np.array([1, 0])

    features = pd.DataFrame(
        {
            "daily_hours": [8.0, 9.0],
        }
    )

    predictions, probabilities = inference.score_batch(
        model,
        features,
    )

    np.testing.assert_array_equal(
        predictions,
        [1, 0],
    )

    np.testing.assert_allclose(
        probabilities,
        [0.20, 0.10],
    )

    assert predictions.dtype == np.int32
    assert probabilities.dtype == np.float64

    model.predict.assert_called_once_with(features)


@pytest.mark.parametrize(
    "probability",
    [np.nan, -0.1, 1.1],
)
def test_invalid_probabilities_rejected(
    probability,
) -> None:
    model = Mock()

    model.classes_ = np.array([0, 1])

    model.predict_proba.return_value = np.array([[1 - probability, probability]])

    model.predict.return_value = np.array([0])

    with pytest.raises(ValueError):
        inference.score_batch(
            model,
            pd.DataFrame({"daily_hours": [8.0]}),
        )


def test_batch_output_preserves_raw_features(
    tmp_path,
    monkeypatch,
) -> None:
    raw = pd.DataFrame(
        {
            "emp_id": ["EMP_1", "EMP_2"],
            "event_timestamp": pd.to_datetime(["2026-08-01", "2026-08-01"], utc=True),
            "daily_hours": [8.0, 10.0],
            "enps_score": [np.nan, 7.0],
        }
    )

    signature = infer_signature(
        pd.DataFrame(
            {
                "daily_hours": [8.0, 9.0],
                "enps_score": [7.0, 8.0],
            }
        )
    )

    model = Mock()
    model.classes_ = np.array([0, 1])

    model.predict_proba.return_value = np.array(
        [
            [0.8, 0.2],
            [0.9, 0.1],
        ]
    )

    model.predict.return_value = np.array([1, 0])

    monkeypatch.setattr(
        inference.mlflow,
        "set_tracking_uri",
        Mock(),
    )

    monkeypatch.setattr(
        inference,
        "resolve_model_uri",
        lambda uri: (
            "models:/employee_churn/1",
            "employee_churn",
            "1",
        ),
    )

    monkeypatch.setattr(
        inference,
        "read_batch",
        lambda path: raw.copy(),
    )

    monkeypatch.setattr(
        inference,
        "enrich_features",
        lambda data, path, history: data.copy(),
    )

    monkeypatch.setattr(
        inference,
        "get_model_info",
        lambda uri: SimpleNamespace(signature=signature),
    )

    monkeypatch.setattr(
        inference.mlflow.sklearn,
        "load_model",
        Mock(return_value=model),
    )

    output = tmp_path / "predictions.parquet"

    inference.run(
        input_path=tmp_path / "input.parquet",
        output_path=output,
        batch_name="T2_drift",
        model_uri="models:/employee_churn@champion",
        history_paths=[],
    )

    result = pd.read_parquet(output)

    pd.testing.assert_frame_equal(
        result[raw.columns],
        raw,
    )

    assert len(result) == 2
    assert result["enps_score"].isna().sum() == 1
    assert result["batch_name"].eq("T2_drift").all()
    assert result["model_version"].eq("1").all()

    assert result["model_uri"].eq("models:/employee_churn@champion").all()

    assert result["resolved_model_uri"].eq("models:/employee_churn/1").all()

    np.testing.assert_array_equal(
        result["prediction"],
        [1, 0],
    )

    np.testing.assert_allclose(
        result["prediction_proba"],
        [0.2, 0.1],
    )
