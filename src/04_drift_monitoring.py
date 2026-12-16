"""Milestone 4: Data drift and data-quality monitoring."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import math
from contextlib import closing
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.metrics import MissingValueCount, ValueDrift
from evidently.presets import DataDriftPreset
from prometheus_client import (
    CollectorRegistry,
    Gauge,
    push_to_gateway,
)

from src.common.config import (
    METRIC_DATA_DRIFT_PSI,
    METRIC_DATASET_DRIFT_DETECTED,
    METRIC_DATASET_DRIFT_SHARE,
    METRIC_MEAN_PREDICTED_PROB,
    METRIC_MISSING_VALUE_RATIO,
    METRIC_PREDICTION_DRIFT_SCORE,
    PUSHGATEWAY_JOB_NAME,
    Settings,
)

MONITORED_FEATURES = [
    "department",
    "seniority_level",
    "work_mode",
    "hourly_rate_eur",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "is_weekend_work",
    "billable_ratio",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
]

FEATURE_PSI_THRESHOLD = 0.1
DATASET_DRIFT_THRESHOLD = 0.3
PREDICTION_PSI_THRESHOLD = 0.2
ENPS_MISSING_THRESHOLD = 0.05

PREDICTION_COLUMN = "prediction_proba"


def finite_float(value) -> float:
    """Reject invalid monitoring metric values."""

    result = float(value)

    if not math.isfinite(result):
        raise ValueError(f"Non-finite monitoring metric: {value}")

    return result


def single_metadata(
    data: pd.DataFrame,
    column: str,
) -> str:
    """Read a single consistent batch metadata value."""

    if column not in data:
        raise ValueError(f"Missing metadata: {column}")

    values = data[column].dropna().astype(str).unique()

    if len(values) != 1 or data[column].isna().any():
        raise ValueError(f"Inconsistent batch metadata: {column}")

    return str(values[0])


def validate_probabilities(
    data: pd.DataFrame,
) -> None:
    """Validate churn probability values."""

    values = data[PREDICTION_COLUMN]

    if not values.between(0, 1).all():
        raise ValueError("Invalid prediction probabilities.")


def align_monitoring_data(
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Align raw monitored attributes and optional predictions."""

    if reference.empty or current.empty:
        raise ValueError("Monitoring datasets must not be empty.")

    for name, frame in [
        ("reference", reference),
        ("current", current),
    ]:
        missing = set(MONITORED_FEATURES) - set(frame.columns)

        if missing:
            raise ValueError(f"Missing {name} features: {sorted(missing)}")

    if PREDICTION_COLUMN not in current:
        raise ValueError("Current batch must contain predictions.")

    validate_probabilities(current)

    compare_predictions = PREDICTION_COLUMN in reference

    if compare_predictions:
        validate_probabilities(reference)

        for column in ["model_name", "model_version"]:
            if single_metadata(reference, column) != single_metadata(current, column):
                raise ValueError(f"Reference and current {column} differ.")

    columns = MONITORED_FEATURES.copy()

    if compare_predictions:
        columns.append(PREDICTION_COLUMN)

    ref = reference[columns].copy()
    curr = current[columns].copy()

    for column in [
        "department",
        "seniority_level",
        "work_mode",
    ]:
        ref[column] = ref[column].astype(object)
        curr[column] = curr[column].astype(object)

    return ref, curr, compare_predictions


def build_report(
    compare_predictions: bool,
) -> Report:
    """Build the Evidently drift and quality report."""

    metrics = [
        DataDriftPreset(
            columns=MONITORED_FEATURES,
            method="psi",
            threshold=FEATURE_PSI_THRESHOLD,
            drift_share=DATASET_DRIFT_THRESHOLD,
        ),
        MissingValueCount(column="enps_score"),
    ]

    if compare_predictions:
        metrics.append(
            ValueDrift(
                column=PREDICTION_COLUMN,
                method="psi",
                threshold=PREDICTION_PSI_THRESHOLD,
            )
        )

    return Report(
        metrics,
        include_tests=True,
    )


def extract_drift_metrics(
    result: dict,
    compare_predictions: bool,
) -> dict:
    """Extract Evidently 0.7 metric values."""

    feature_psi = {}
    drifted_share = None
    prediction_psi = None

    for metric in result["metrics"]:
        config = metric.get("config", {})
        metric_type = config.get("type", "")

        if metric_type.endswith(":DriftedColumnsCount"):
            drifted_share = finite_float(metric["value"]["share"])

        elif metric_type.endswith(":ValueDrift"):
            column = config["column"]
            value = finite_float(metric["value"])

            if column == PREDICTION_COLUMN:
                prediction_psi = value

            elif column in MONITORED_FEATURES:
                feature_psi[column] = value

    if drifted_share is None:
        raise ValueError("Missing dataset drift share.")

    if set(feature_psi) != set(MONITORED_FEATURES):
        missing = set(MONITORED_FEATURES) - set(feature_psi)

        raise ValueError(f"Missing feature PSI values: {sorted(missing)}")

    if compare_predictions and prediction_psi is None:
        raise ValueError("Missing prediction drift metric.")

    if not 0 <= drifted_share <= 1:
        raise ValueError("Invalid drift share.")

    prediction_score = prediction_psi if compare_predictions else 0.0

    dataset_drift = (
        drifted_share >= DATASET_DRIFT_THRESHOLD or prediction_score >= PREDICTION_PSI_THRESHOLD
    )

    return {
        "feature_psi": feature_psi,
        "drifted_features_share": drifted_share,
        "max_feature_psi": max(feature_psi.values()),
        "prediction_drift_score": prediction_score,
        "prediction_drift_measured": compare_predictions,
        "dataset_drift_detected": dataset_drift,
    }


def summarize_batch(
    current: pd.DataFrame,
    drift: dict,
) -> dict:
    """Combine drift and observed data-quality metrics."""

    summary = drift.copy()

    summary["model_name"] = single_metadata(current, "model_name")

    summary["model_version"] = single_metadata(current, "model_version")

    summary["missing_ratios"] = {
        feature: finite_float(current[feature].isna().mean()) for feature in MONITORED_FEATURES
    }

    summary["enps_missing_ratio"] = summary["missing_ratios"]["enps_score"]

    summary["daily_hours_mean"] = finite_float(current["daily_hours"].mean())

    summary["mean_predicted_prob"] = finite_float(current[PREDICTION_COLUMN].mean())

    summary["enps_quality_alert"] = summary["enps_missing_ratio"] > ENPS_MISSING_THRESHOLD

    return summary


def build_prometheus_registry(
    summary: dict,
) -> CollectorRegistry:
    """Create isolated Prometheus gauges for one batch."""

    registry = CollectorRegistry()

    feature_gauge = Gauge(
        METRIC_DATA_DRIFT_PSI,
        "Population Stability Index for monitored features",
        ["feature"],
        registry=registry,
    )

    for feature, psi in summary["feature_psi"].items():
        feature_gauge.labels(feature=feature).set(psi)

    missing_gauge = Gauge(
        METRIC_MISSING_VALUE_RATIO,
        "Missing value ratio for monitored features",
        ["feature"],
        registry=registry,
    )

    for feature, ratio in summary["missing_ratios"].items():
        missing_gauge.labels(feature=feature).set(ratio)

    scalar_metrics = [
        (
            METRIC_DATASET_DRIFT_SHARE,
            "Share of drifted input features",
            summary["drifted_features_share"],
        ),
        (
            METRIC_DATASET_DRIFT_DETECTED,
            "Dataset or prediction drift detected",
            float(summary["dataset_drift_detected"]),
        ),
        (
            METRIC_PREDICTION_DRIFT_SCORE,
            "Prediction population stability index",
            summary["prediction_drift_score"],
        ),
        (
            METRIC_MEAN_PREDICTED_PROB,
            "Mean predicted churn probability",
            summary["mean_predicted_prob"],
        ),
    ]

    for name, description, value in scalar_metrics:
        Gauge(
            name,
            description,
            registry=registry,
        ).set(value)

    return registry


def publish_prometheus(
    summary: dict,
    batch_name: str,
    gateway_url: str,
) -> None:
    """Publish batch metrics to Prometheus Pushgateway."""

    registry = build_prometheus_registry(summary)

    push_to_gateway(
        gateway_url,
        job=PUSHGATEWAY_JOB_NAME,
        grouping_key={"batch": batch_name},
        registry=registry,
        timeout=30,
    )

    print("PROMETHEUS PUSH: OK", flush=True)


def get_postgres_driver():
    """Select an installed PostgreSQL DB-API driver."""

    for name in ["psycopg", "psycopg2"]:
        if importlib.util.find_spec(name) is not None:
            return importlib.import_module(name)

    raise RuntimeError("No PostgreSQL driver available.")


def persist_postgres(
    summary: dict,
    batch_name: str,
    report_path: Path,
    dsn: str,
) -> None:
    """Persist one monitoring run in PostgreSQL."""

    driver = get_postgres_driver()

    sql = """
        INSERT INTO drift_runs (
            batch_name,
            model_name,
            model_version,
            dataset_drift_detected,
            drifted_features_share,
            max_feature_psi,
            prediction_drift_score,
            enps_missing_ratio,
            daily_hours_mean,
            mean_predicted_prob,
            report_path
        )
        VALUES (
            %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s
        )
        RETURNING id
    """

    values = (
        batch_name,
        summary["model_name"],
        summary["model_version"],
        bool(summary["dataset_drift_detected"]),
        summary["drifted_features_share"],
        summary["max_feature_psi"],
        summary["prediction_drift_score"],
        summary["enps_missing_ratio"],
        summary["daily_hours_mean"],
        summary["mean_predicted_prob"],
        str(report_path),
    )

    with closing(driver.connect(dsn)) as connection:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(sql, values)
                run_id = cursor.fetchone()[0]

    print("POSTGRES INSERT: OK", flush=True)
    print("MONITORING RUN ID:", run_id, flush=True)


def run(
    reference_path: Path,
    current_path: Path,
    batch_name: str,
    html_report_path: Path | None = None,
) -> None:
    """Execute the complete batch monitoring pipeline."""

    settings = Settings.from_env()

    print("BATCH:", batch_name, flush=True)
    print("REFERENCE:", reference_path, flush=True)
    print("CURRENT:", current_path, flush=True)

    reference = pd.read_parquet(reference_path)
    current = pd.read_parquet(current_path)

    if single_metadata(current, "batch_name") != batch_name:
        raise ValueError("Batch name does not match scored data.")

    ref, curr, compare_predictions = align_monitoring_data(
        reference,
        current,
    )

    print("REFERENCE SHAPE:", ref.shape, flush=True)
    print("CURRENT SHAPE:", curr.shape, flush=True)
    print("MONITORED FEATURES:", len(MONITORED_FEATURES))
    print("PREDICTION DRIFT ENABLED:", compare_predictions)

    if not compare_predictions:
        print(
            "WARNING: Reference has no predictions. Prediction drift is not measured.",
            flush=True,
        )

    report = build_report(compare_predictions)

    print("RUNNING EVIDENTLY REPORT...", flush=True)

    snapshot = report.run(
        reference_data=ref,
        current_data=curr,
    )

    drift = extract_drift_metrics(
        snapshot.dict(),
        compare_predictions,
    )

    summary = summarize_batch(current, drift)

    if html_report_path is None:
        html_report_path = settings.reports_dir / f"drift_{batch_name}.html"

    html_report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    snapshot.save_html(str(html_report_path))

    print("HTML REPORT:", html_report_path, flush=True)

    print("\nFEATURE PSI:")

    for name, value in sorted(
        summary["feature_psi"].items(),
        key=lambda item: item[1],
        reverse=True,
    ):
        status = "DRIFT" if value >= FEATURE_PSI_THRESHOLD else "STABLE"

        print(f"{name:28s} {value:12.6f} {status}")

    print("\nMONITORING SUMMARY:")

    for name, value in summary.items():
        if name not in ["feature_psi", "missing_ratios"]:
            print(f"{name}: {value}")

    publish_prometheus(
        summary,
        batch_name,
        settings.pushgateway_url,
    )

    persist_postgres(
        summary,
        batch_name,
        html_report_path,
        settings.monitoring_postgres_dsn,
    )

    print(
        "Milestone 4 monitoring completed successfully.",
        flush=True,
    )


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(description="Evaluate production data and prediction drift.")

    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--current",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--batch-name",
        required=True,
    )

    parser.add_argument(
        "--html-report",
        type=Path,
        default=None,
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    run(
        reference_path=args.reference,
        current_path=args.current,
        batch_name=args.batch_name,
        html_report_path=args.html_report,
    )
