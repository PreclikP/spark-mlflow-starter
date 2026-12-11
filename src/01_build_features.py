"""Milestone 1: PySpark feature engineering and Feast materialization."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

import boto3
import pandas as pd
from feast import FeatureStore
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from feature_repo.features import (
    OFFLINE_FEATURES_URI,
    S3_ENDPOINT_URL,
    employee,
    employee_churn_features,
    employee_churn_source,
)
from src.common.spark_session import get_spark_session


def compute_rolling_features(df: DataFrame) -> DataFrame:
    """Compute historical behavioral features per employee."""

    window_7d = Window.partitionBy("emp_id").orderBy("event_timestamp").rowsBetween(-6, 0)

    window_30d = Window.partitionBy("emp_id").orderBy("event_timestamp").rowsBetween(-29, 0)

    return (
        df.withColumn(
            "avg_daily_hours_7d",
            F.avg("daily_hours").over(window_7d),
        )
        .withColumn(
            "avg_daily_hours_30d",
            F.avg("daily_hours").over(window_30d),
        )
        .withColumn(
            "overtime_days_7d",
            F.sum(F.when(F.col("daily_hours") > 9.0, 1).otherwise(0)).over(window_7d).cast("int"),
        )
        .withColumn(
            "weekend_work_days_30d",
            F.sum("is_weekend_work").over(window_30d).cast("int"),
        )
        .withColumn(
            "avg_billable_ratio_30d",
            F.avg("billable_ratio").over(window_30d),
        )
        .withColumn(
            "created_timestamp",
            F.current_timestamp(),
        )
    )


def write_offline_features(
    features: DataFrame,
    output_uri: str,
) -> None:
    """Write the engineered feature table to MinIO."""

    uri = urlparse(output_uri)

    if uri.scheme not in ("s3", "s3a"):
        raise ValueError(f"Unsupported output URI: {output_uri}")

    bucket = uri.netloc
    key = uri.path.lstrip("/")

    # Keep target labels outside the feature store.
    pdf = features.drop("churned_within_30d").toPandas()

    # Preserve UTC timestamps for point-in-time joins.
    for column in ("event_timestamp", "created_timestamp"):
        pdf[column] = pd.to_datetime(pdf[column], utc=True)

    s3 = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT_URL,
    )

    with TemporaryDirectory() as temp_dir:
        local_path = Path(temp_dir) / "features.parquet"

        pdf.to_parquet(
            local_path,
            engine="pyarrow",
            index=False,
        )

        s3.upload_file(
            str(local_path),
            bucket,
            key,
        )

    print(f"Offline features written: {output_uri}", flush=True)
    print(f"Feature table shape: {pdf.shape}", flush=True)


def sync_feast(
    input_path: Path,
    feast_repo: Path,
) -> None:
    """Register features, materialize Redis, and verify retrieval."""

    print("Initializing Feast Feature Store...", flush=True)

    store = FeatureStore(repo_path=str(feast_repo))

    # Register entity, source, and Feature View.
    store.apply(
        [
            employee,
            employee_churn_source,
            employee_churn_features,
        ]
    )

    print("Feast definitions applied.", flush=True)

    # Read timestamps and sample data from the original dataset.
    raw = pd.read_parquet(
        input_path,
        columns=[
            "emp_id",
            "event_timestamp",
            "daily_hours",
        ],
    )

    raw["event_timestamp"] = pd.to_datetime(
        raw["event_timestamp"],
        utc=True,
    )

    start = raw["event_timestamp"].min()
    end = raw["event_timestamp"].max() + pd.Timedelta(days=1)

    print(
        f"Materializing features from {start} to {end}...",
        flush=True,
    )

    # Materialize the latest features for each employee into Redis.
    store.materialize(
        start_date=start.to_pydatetime(),
        end_date=end.to_pydatetime(),
        feature_views=["employee_churn_features"],
    )

    print("Redis materialization completed.", flush=True)

    # Prepare feature references.
    feature_names = [field.name for field in employee_churn_features.features]

    feature_refs = [f"employee_churn_features:{name}" for name in feature_names]

    # Select an employee with historical observations.
    emp_id = raw["emp_id"].iloc[0]

    history = raw.loc[raw["emp_id"] == emp_id].sort_values("event_timestamp").reset_index(drop=True)

    # Independently calculate expected rolling averages.
    history["expected_avg_7d"] = history["daily_hours"].rolling(window=7, min_periods=1).mean()

    sample = history.iloc[sorted({0, min(1, len(history) - 1), len(history) - 1})].copy()

    entity_df = sample[["emp_id", "event_timestamp"]].copy()

    # Query the first day after midnight, before the next observation.
    entity_df.iloc[
        0,
        entity_df.columns.get_loc("event_timestamp"),
    ] += pd.Timedelta(hours=12)

    historical = store.get_historical_features(
        entity_df=entity_df,
        features=feature_refs,
    ).to_df()

    historical = historical.sort_values("event_timestamp").reset_index(drop=True)

    expected = sample["expected_avg_7d"].reset_index(drop=True)

    assert len(historical) == len(entity_df), "Historical join changed the number of rows."

    assert historical[feature_names].notna().all().all(), (
        "Historical features contain missing values."
    )

    for actual, expected_value in zip(
        historical["avg_daily_hours_7d"],
        expected,
        strict=True,
    ):
        assert math.isclose(
            actual,
            expected_value,
            rel_tol=1e-8,
            abs_tol=1e-8,
        ), "Point-in-time feature mismatch."

    print("Historical feature retrieval: OK", flush=True)
    print("Point-in-time verification: OK", flush=True)

    print(
        historical[
            [
                "emp_id",
                "event_timestamp",
                "avg_daily_hours_7d",
                "avg_daily_hours_30d",
                "enps_score",
            ]
        ].to_string(index=False)
    )

    # Verify latest online features from Redis.
    online = store.get_online_features(
        features=feature_refs,
        entity_rows=[{"emp_id": emp_id}],
    ).to_dict()

    for name in feature_names:
        assert name in online, f"Missing online feature: {name}"
        assert len(online[name]) == 1
        assert pd.notna(online[name][0]), f"Null online feature: {name}"

    assert math.isclose(
        online["avg_daily_hours_7d"][0],
        history["expected_avg_7d"].iloc[-1],
        rel_tol=1e-8,
        abs_tol=1e-8,
    ), "Online feature does not match latest historical value."

    print("Online feature retrieval: OK", flush=True)
    print(f"Online employee: {emp_id}")
    print(online)

    print("Milestone 1 completed successfully.", flush=True)


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
) -> None:
    """Build rolling features and synchronize Feast."""

    if not skip_materialize and output_uri != OFFLINE_FEATURES_URI:
        raise ValueError(
            f"Feast materialization requires the configured offline URI: {OFFLINE_FEATURES_URI}"
        )

    print("Starting PySpark feature engineering...", flush=True)

    spark = get_spark_session("CorpTechFeatureEngineering")

    try:
        df = spark.read.parquet(str(input_path))

        features = compute_rolling_features(df)

        write_offline_features(features, output_uri)

    finally:
        spark.stop()

    if skip_materialize:
        print("Feast materialization skipped.", flush=True)
        return

    sync_feast(input_path, feast_repo)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build employee churn features and sync Feast.")

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Input raw Parquet dataset.",
    )

    parser.add_argument(
        "--output-uri",
        default=OFFLINE_FEATURES_URI,
        help="Target MinIO S3 URI for offline features.",
    )

    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=Path("feature_repo"),
        help="Path to the Feast repository.",
    )

    parser.add_argument(
        "--skip-materialize",
        action="store_true",
        help="Skip Feast apply and materialization.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    run(
        input_path=args.input,
        output_uri=args.output_uri,
        feast_repo=args.feast_repo,
        skip_materialize=args.skip_materialize,
    )
