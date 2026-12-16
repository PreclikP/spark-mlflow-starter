"""Tests for Milestone 2 training and champion promotion."""

from __future__ import annotations

import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

training = importlib.import_module("src.02_train_model")


def test_business_profit() -> None:
    target = np.array([1, 1, 0, 0])
    predictions = np.array([1, 0, 1, 0])

    assert training.business_profit(target, predictions) == 11_000


def test_business_profit_without_intervention() -> None:
    target = np.array([1, 0, 1, 0])
    predictions = np.zeros(4, dtype=int)

    assert training.business_profit(target, predictions) == 0


def test_threshold_optimization() -> None:
    target = np.array([0, 1, 0, 1])
    probabilities = np.array([0.1, 0.9, 0.2, 0.8])

    threshold = training.optimize_threshold(
        target,
        probabilities,
    )

    predictions = (probabilities >= threshold).astype(int)

    assert training.business_profit(target, predictions) == 26_000


def test_temporal_split() -> None:
    data = pd.DataFrame(
        {
            "event_timestamp": pd.to_datetime(
                [
                    "2026-05-13",
                    "2026-05-14",
                    "2026-05-15",
                    "2026-05-16",
                ],
                utc=True,
            ),
            training.TARGET: [0, 1, 0, 1],
        }
    )

    train, validation = training.temporal_split(
        data,
        "2026-05-15",
    )

    assert len(train) == 2
    assert len(validation) == 2

    assert train["event_timestamp"].max() < validation["event_timestamp"].min()


@pytest.mark.parametrize(
    "family",
    ["logistic_regression", "lightgbm"],
)
def test_model_pipeline(family: str) -> None:
    rng = np.random.default_rng(42)

    data = pd.DataFrame({name: rng.normal(size=100) for name in training.NUMERICAL_FEATURES})

    for name in training.CATEGORICAL_FEATURES:
        data[name] = ["A", "B"] * 50

    data = data[training.FEATURE_COLUMNS]
    target = np.array([0, 1] * 50)

    data.loc[0, "enps_score"] = np.nan

    model = training.build_pipeline(family)
    model.fit(data, target)

    probabilities = model.predict_proba(data)

    assert probabilities.shape == (100, 2)
    assert np.isfinite(probabilities).all()

    new_data = data.head(5).copy()
    new_data["department"] = "unseen_department"

    predictions = model.predict(new_data)

    assert len(predictions) == 5


@pytest.mark.parametrize(
    "current_profit,should_promote",
    [
        (None, True),
        (100_000.0, True),
        (200_000.0, False),
        (300_000.0, False),
    ],
)
def test_champion_promotion(
    monkeypatch,
    current_profit,
    should_promote,
) -> None:
    client = Mock()

    monkeypatch.setattr(
        training,
        "MlflowClient",
        lambda: client,
    )

    if current_profit is None:
        client.get_registered_model.side_effect = training.MlflowException(
            "Model does not exist",
            error_code=RESOURCE_DOES_NOT_EXIST,
        )
    else:
        client.get_registered_model.return_value = SimpleNamespace(aliases={"champion": "1"})

    register = Mock(return_value=SimpleNamespace(version="2"))

    monkeypatch.setattr(
        training.mlflow,
        "register_model",
        register,
    )

    monkeypatch.setattr(
        training.mlflow.sklearn,
        "load_model",
        Mock(),
    )

    monkeypatch.setattr(
        training,
        "prepare_features",
        lambda data: data,
    )

    monkeypatch.setattr(
        training,
        "evaluate_model",
        lambda *args: {"business_profit_eur": current_profit},
    )

    candidate = {
        "model_family": "lightgbm",
        "model_uri": "models:/candidate",
        "business_profit_eur": 200_000.0,
    }

    validation = pd.DataFrame({training.TARGET: [0, 1]})

    training.promote_champion(
        candidate,
        validation,
        "test_model",
        "champion",
    )

    if should_promote:
        register.assert_called_once_with(
            model_uri="models:/candidate",
            name="test_model",
        )

        client.set_registered_model_alias.assert_called_once_with(
            name="test_model",
            alias="champion",
            version="2",
        )
    else:
        register.assert_not_called()
        client.set_registered_model_alias.assert_not_called()
