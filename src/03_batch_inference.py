"""Milestone 3: Registry-based batch inference."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import get_model_info
from pyspark.sql import functions as F

from src.common.config import Settings
from src.common.spark_session import get_spark_session

ENTITY_COLUMNS = ["emp_id", "event_timestamp"]

ROLLING_COLUMNS = [
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
]

ROLLING_INPUT_COLUMNS = ENTITY_COLUMNS + [
    "daily_hours",
    "is_weekend_work",
    "billable_ratio",
]


def default_history_paths(input_path: Path) -> list[Path]:
    """Select preceding production history."""

    directory = input_path.parent

    if input_path.name == "raw_T1_prod_normal.parquet":
        return [
            directory / "raw_T0_train.parquet",
        ]

    if input_path.name == "raw_T2_prod_drift.parquet":
        return [
            directory / "raw_T0_train.parquet",
            directory / "raw_T1_prod_normal.parquet",
        ]

    return []


def resolve_model_uri(
    model_uri: str,
) -> tuple[str, str, str]:
    """Resolve registry aliases to immutable model versions."""

    if not model_uri.startswith("models:/"):
        raise ValueError("Inference requires an MLflow registry URI.")

    reference = model_uri.removeprefix("models:/")
    client = MlflowClient()

    if "@" in reference:
        name, alias = reference.rsplit("@", 1)

        version = client.get_model_version_by_alias(name, alias)

    elif "/" in reference:
        name, version_number = reference.rsplit("/", 1)

        if not version_number.isdigit():
            raise ValueError("Use a registered model alias or numeric version.")

        version = client.get_model_version(name, version_number)

    else:
        raise ValueError("Expected models:/name@alias or models:/name/version.")

    resolved_uri = f"models:/{name}/{version.version}"

    return resolved_uri, name, str(version.version)


def read_batch(input_path: Path) -> pd.DataFrame:
    """Read and validate production observations."""

    raw = pd.read_parquet(input_path)

    if raw.empty:
        raise ValueError("Production batch is empty.")

    missing = set(ROLLING_INPUT_COLUMNS) - set(raw.columns)

    if missing:
        raise ValueError(f"Missing required input columns: {sorted(missing)}")

    raw["event_timestamp"] = pd.to_datetime(
        raw["event_timestamp"],
        utc=True,
    )

    if raw[ENTITY_COLUMNS].isna().any().any():
        raise ValueError("Null employee identifiers or timestamps.")

    if raw.duplicated(ENTITY_COLUMNS).any():
        raise ValueError("Duplicate employee timestamps.")

    return raw


def enrich_features(
    raw: pd.DataFrame,
    input_path: Path,
    history_paths: list[Path],
) -> pd.DataFrame:
    """Reuse the Milestone 1 rolling feature implementation."""

    feature_engineering = importlib.import_module("src.01_build_features")

    batch_start = raw["event_timestamp"].min()

    for path in history_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required history not found: {path}")

    spark = get_spark_session("CorpTechBatchInference")

    try:
        spark.conf.set("spark.sql.session.timeZone", "UTC")

        current = (
            spark.read.parquet(str(input_path))
            .select(*ROLLING_INPUT_COLUMNS)
            .withColumn("_is_current", F.lit(True))
        )

        combined = current

        for path in history_paths:
            if path.resolve() == input_path.resolve():
                continue

            historical = (
                spark.read.parquet(str(path))
                .select(*ROLLING_INPUT_COLUMNS)
                .filter(F.col("event_timestamp") < F.lit(batch_start.to_pydatetime()))
                .withColumn("_is_current", F.lit(False))
            )

            combined = combined.unionByName(historical)

        duplicates = (
            combined.groupBy(*ENTITY_COLUMNS).count().filter(F.col("count") > 1).limit(1).count()
        )

        if duplicates:
            raise ValueError("Duplicate employee timestamps in feature history.")

        engineered = (
            feature_engineering.compute_rolling_features(combined)
            .filter(F.col("_is_current"))
            .select(*ENTITY_COLUMNS, *ROLLING_COLUMNS)
            .toPandas()
        )

    finally:
        spark.stop()

    engineered["event_timestamp"] = pd.to_datetime(
        engineered["event_timestamp"],
        utc=True,
    )

    result = raw.drop(
        columns=ROLLING_COLUMNS,
        errors="ignore",
    ).merge(
        engineered,
        on=ENTITY_COLUMNS,
        how="left",
        validate="one_to_one",
        indicator=True,
        sort=False,
    )

    if not result["_merge"].eq("both").all():
        raise ValueError("Rolling feature join lost observations.")

    result = result.drop(columns="_merge")

    if len(result) != len(raw):
        raise ValueError("Feature engineering changed row count.")

    return result


def prepare_model_inputs(
    data: pd.DataFrame,
    signature,
) -> pd.DataFrame:
    """Align columns and data types to the model signature."""

    if signature is None or signature.inputs is None:
        raise ValueError("Registered model has no input signature.")

    specifications = signature.inputs.inputs
    names = [spec.name for spec in specifications]

    if any(name is None for name in names):
        raise ValueError("Expected a named tabular model signature.")

    missing = set(names) - set(data.columns)

    if missing:
        raise ValueError(f"Missing model features: {sorted(missing)}")

    forbidden = {
        "emp_id",
        "event_timestamp",
        "churned_within_30d",
    }

    if forbidden.intersection(names):
        raise ValueError("Unexpected entity or target in model inputs.")

    features = data[names].copy()

    for spec in specifications:
        name = spec.name
        dtype = spec.type.name

        if dtype == "string":
            values = features[name].astype(object)

            features[name] = values.where(
                values.notna(),
                np.nan,
            )

        elif dtype in {"double", "float", "integer", "long"}:
            features[name] = pd.to_numeric(
                features[name],
                errors="raise",
            ).astype("float64")

        else:
            raise ValueError(f"Unsupported signature type: {dtype}")

    return features


def score_batch(
    model,
    features: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate churn probabilities and binary predictions."""

    classes = np.asarray(model.classes_)

    if set(classes.tolist()) != {0, 1}:
        raise ValueError("Expected binary classes 0 and 1.")

    positive_index = int(np.flatnonzero(classes == 1)[0])

    probabilities = np.asarray(model.predict_proba(features))[:, positive_index]

    predictions = np.asarray(model.predict(features))

    if probabilities.shape != (len(features),) or predictions.shape != (len(features),):
        raise ValueError("Prediction count mismatch.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite prediction probabilities.")

    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Probabilities outside [0, 1].")

    if not np.isin(predictions, [0, 1]).all():
        raise ValueError("Non-binary predictions.")

    return (
        predictions.astype("int32"),
        probabilities.astype("float64"),
    )


def run(
    input_path: Path,
    output_path: Path,
    batch_name: str,
    model_uri: str,
    history_paths: list[Path] | None = None,
) -> None:
    """Score one production batch without retraining."""

    settings = Settings.from_env()

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    resolved_uri, model_name, model_version = resolve_model_uri(model_uri)

    print("BATCH:", batch_name, flush=True)
    print("MODEL URI:", model_uri, flush=True)
    print("RESOLVED MODEL:", resolved_uri, flush=True)

    raw = read_batch(input_path)

    if history_paths is None:
        history_paths = default_history_paths(input_path)

    print("INPUT ROWS:", len(raw), flush=True)

    print(
        "HISTORY:",
        [str(path) for path in history_paths],
        flush=True,
    )

    # Complete Spark processing before loading the model.
    data = enrich_features(
        raw,
        input_path,
        history_paths,
    )

    model_info = get_model_info(resolved_uri)

    features = prepare_model_inputs(
        data,
        model_info.signature,
    )

    print(
        "MODEL FEATURE SHAPE:",
        features.shape,
        flush=True,
    )

    model = mlflow.sklearn.load_model(resolved_uri)

    predictions, probabilities = score_batch(
        model,
        features,
    )

    # Preserve raw monitored attributes and null values.
    data["prediction"] = predictions
    data["prediction_proba"] = probabilities
    data["batch_name"] = batch_name
    data["model_uri"] = model_uri
    data["model_name"] = model_name
    data["model_version"] = model_version
    data["resolved_model_uri"] = resolved_uri

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    data.to_parquet(
        output_path,
        index=False,
    )

    print("OUTPUT:", output_path, flush=True)
    print("OUTPUT ROWS:", len(data), flush=True)

    print(
        "eNPS MISSING RATIO:",
        data["enps_score"].isna().mean(),
        flush=True,
    )

    print(
        "MEAN DAILY HOURS:",
        data["daily_hours"].mean(),
        flush=True,
    )

    print(
        "MEAN PREDICTED PROBABILITY:",
        probabilities.mean(),
        flush=True,
    )

    print(
        "POSITIVE PREDICTIONS:",
        int(predictions.sum()),
        flush=True,
    )

    print(
        "POSITIVE PREDICTION RATE:",
        predictions.mean(),
        flush=True,
    )

    print(
        "Milestone 3 batch completed successfully.",
        flush=True,
    )


def parse_args() -> argparse.Namespace:

    settings = Settings.from_env()

    default_uri = f"models:/{settings.mlflow_model_name}@{settings.mlflow_champion_alias}"

    parser = argparse.ArgumentParser(description="Run batch inference via MLflow Registry.")

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--batch-name",
        required=True,
    )

    parser.add_argument(
        "--model-uri",
        default=default_uri,
    )

    parser.add_argument(
        "--history-input",
        type=Path,
        action="append",
        default=None,
        help="Optional preceding history Parquet; repeatable.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    run(
        input_path=args.input,
        output_path=args.output,
        batch_name=args.batch_name,
        model_uri=args.model_uri,
        history_paths=args.history_input,
    )
