"""Tests for Milestone 4 drift monitoring."""

from __future__ import annotations

import importlib
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

monitoring = importlib.import_module("src.04_drift_monitoring")


def sample_batch() -> pd.DataFrame:
    data = pd.DataFrame(
        {feature: [1.0, 2.0, 3.0, 4.0] for feature in monitoring.MONITORED_FEATURES}
    )

    for column in [
        "department",
        "seniority_level",
        "work_mode",
    ]:
        data[column] = ["A", "B", "A", "B"]

    data["prediction_proba"] = [0.1, 0.2, 0.3, 0.4]
    data["model_name"] = "employee_churn"
    data["model_version"] = "1"
    data["batch_name"] = "T2_drift"

    return data


def sample_result(
    drift_share: float,
    prediction_psi: float | None,
) -> dict:
    metrics = [
        {
            "config": {
                "type": "evidently:metric_v2:DriftedColumnsCount",
            },
            "value": {
                "share": drift_share,
                "count": drift_share * 16,
            },
        },
    ]

    for feature in monitoring.MONITORED_FEATURES:
        metrics.append(
            {
                "config": {
                    "type": "evidently:metric_v2:ValueDrift",
                    "column": feature,
                },
                "value": 4.4 if feature == "daily_hours" else 0.01,
            }
        )

    if prediction_psi is not None:
        metrics.append(
            {
                "config": {
                    "type": "evidently:metric_v2:ValueDrift",
                    "column": "prediction_proba",
                },
                "value": prediction_psi,
            }
        )

    return {"metrics": metrics}


@pytest.mark.parametrize(
    "share,prediction_psi,expected",
    [
        (0.125, 0.10, False),
        (0.30, 0.10, True),
        (0.125, 0.20, True),
        (0.1875, 0.29, True),
        (0.125, 0.3396, True),
    ],
)
def test_dataset_drift_thresholds(
    share,
    prediction_psi,
    expected,
) -> None:
    result = monitoring.extract_drift_metrics(
        sample_result(share, prediction_psi),
        True,
    )

    assert result["dataset_drift_detected"] is expected
    assert result["prediction_drift_score"] == prediction_psi
    assert result["max_feature_psi"] == 4.4


def test_align_scored_reference() -> None:
    reference = sample_batch()
    current = sample_batch()

    current.loc[0, "enps_score"] = np.nan

    ref, curr, compare_predictions = monitoring.align_monitoring_data(
        reference,
        current,
    )

    assert compare_predictions is True
    assert ref.shape == (4, 17)
    assert curr.shape == (4, 17)
    assert curr["enps_score"].isna().sum() == 1
    assert "model_version" not in curr.columns


def test_align_unscored_reference() -> None:
    reference = sample_batch().drop(columns=["prediction_proba"])

    ref, curr, compare_predictions = monitoring.align_monitoring_data(
        reference,
        sample_batch(),
    )

    assert compare_predictions is False
    assert ref.shape == (4, 16)
    assert curr.shape == (4, 16)


def test_model_version_mismatch_rejected() -> None:
    reference = sample_batch()
    current = sample_batch()
    current["model_version"] = "2"

    with pytest.raises(ValueError, match="model_version"):
        monitoring.align_monitoring_data(
            reference,
            current,
        )


def test_missing_feature_rejected() -> None:
    current = sample_batch().drop(columns=["daily_hours"])

    with pytest.raises(ValueError, match="Missing current features"):
        monitoring.align_monitoring_data(
            sample_batch(),
            current,
        )


@pytest.mark.parametrize(
    "probability",
    [np.nan, -0.1, 1.1],
)
def test_invalid_probability_rejected(
    probability,
) -> None:
    current = sample_batch()
    current.loc[0, "prediction_proba"] = probability

    with pytest.raises(ValueError):
        monitoring.validate_probabilities(current)


def test_prediction_metric_not_measured() -> None:
    result = monitoring.extract_drift_metrics(
        sample_result(0.125, None),
        False,
    )

    assert result["prediction_drift_measured"] is False
    assert result["prediction_drift_score"] == 0.0
    assert result["dataset_drift_detected"] is False


def test_missing_prediction_metric_rejected() -> None:
    with pytest.raises(ValueError, match="Missing prediction"):
        monitoring.extract_drift_metrics(
            sample_result(0.125, None),
            True,
        )


def test_data_quality_summary() -> None:
    current = sample_batch()
    current.loc[0, "enps_score"] = np.nan

    drift = monitoring.extract_drift_metrics(
        sample_result(0.1875, 0.29),
        True,
    )

    summary = monitoring.summarize_batch(
        current,
        drift,
    )

    assert summary["enps_missing_ratio"] == 0.25
    assert summary["enps_quality_alert"] is True
    assert summary["model_version"] == "1"
    assert summary["mean_predicted_prob"] == pytest.approx(0.25)


def test_prometheus_registry() -> None:
    current = sample_batch()
    current.loc[0, "enps_score"] = np.nan

    drift = monitoring.extract_drift_metrics(
        sample_result(0.1875, 0.29),
        True,
    )

    summary = monitoring.summarize_batch(
        current,
        drift,
    )

    registry = monitoring.build_prometheus_registry(summary)

    assert (
        registry.get_sample_value(
            "mlops_data_drift_psi",
            {"feature": "daily_hours"},
        )
        == 4.4
    )

    assert (
        registry.get_sample_value(
            "mlops_missing_value_ratio",
            {"feature": "enps_score"},
        )
        == 0.25
    )

    assert registry.get_sample_value("mlops_dataset_drift_detected") == 1.0

    assert registry.get_sample_value("mlops_dataset_drift_share") == 0.1875

    assert registry.get_sample_value("mlops_prediction_drift_score") == 0.29

    assert registry.get_sample_value("mlops_mean_predicted_churn_prob") == pytest.approx(0.25)


def test_pushgateway_batch_grouping(monkeypatch) -> None:
    summary = monitoring.summarize_batch(
        sample_batch(),
        monitoring.extract_drift_metrics(
            sample_result(0.1875, 0.29),
            True,
        ),
    )

    push = Mock()

    monkeypatch.setattr(
        monitoring,
        "push_to_gateway",
        push,
    )

    monitoring.publish_prometheus(
        summary,
        "T2_drift",
        "http://pushgateway:9091",
    )

    push.assert_called_once()

    assert push.call_args.kwargs["grouping_key"] == {"batch": "T2_drift"}

    assert push.call_args.kwargs["job"] == ("corptech_churn_drift")


def test_non_finite_metric_rejected() -> None:
    with pytest.raises(ValueError):
        monitoring.finite_float(float("nan"))
