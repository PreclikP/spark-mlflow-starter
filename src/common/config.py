"""Shared configuration constants and environment settings for MLOps scripts."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Canonical Prometheus metric names consumed by infra/grafana/dashboards/mlops_drift_dashboard.json
# and infra/grafana/provisioning/alerting/drift_alerts.yml.
METRIC_DATA_DRIFT_PSI = "mlops_data_drift_psi"
METRIC_DATASET_DRIFT_SHARE = "mlops_dataset_drift_share"
METRIC_DATASET_DRIFT_DETECTED = "mlops_dataset_drift_detected"
METRIC_PREDICTION_DRIFT_SCORE = "mlops_prediction_drift_score"
METRIC_MISSING_VALUE_RATIO = "mlops_missing_value_ratio"
METRIC_MEAN_PREDICTED_PROB = "mlops_mean_predicted_churn_prob"

PUSHGATEWAY_JOB_NAME = "corptech_churn_drift"


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables with local stack defaults."""

    mlflow_tracking_uri: str
    mlflow_model_name: str
    mlflow_champion_alias: str
    s3_endpoint_url: str
    aws_access_key_id: str
    aws_secret_access_key: str
    feast_offline_bucket: str
    feast_repo_path: Path
    pushgateway_url: str
    monitoring_postgres_dsn: str
    data_dir: Path
    reports_dir: Path

    @classmethod
    def from_env(cls) -> Settings:
        pg_user = os.getenv("POSTGRES_USER", "mlops")
        pg_password = os.getenv("POSTGRES_PASSWORD", "mlops_local_dev")
        pg_db = os.getenv("MONITORING_DB", "mlops_monitoring")
        default_pg_dsn = f"postgresql://{pg_user}:{pg_password}@postgres:5432/{pg_db}"

        return cls(
            mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"),
            mlflow_model_name=os.getenv("MLFLOW_MODEL_NAME", "corptech_employee_churn"),
            mlflow_champion_alias=os.getenv("MLFLOW_CHAMPION_ALIAS", "champion"),
            s3_endpoint_url=(
                os.getenv("FEAST_S3_ENDPOINT_URL")
                or os.getenv("MLFLOW_S3_ENDPOINT_URL")
                or os.getenv("AWS_S3_ENDPOINT_URL")
                or "http://minio:9000"
            ),
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID", "minioadmin"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY", "minioadmin"),
            feast_offline_bucket=os.getenv("FEAST_OFFLINE_BUCKET", "feast-offline"),
            feast_repo_path=Path(os.getenv("FEAST_REPO_PATH", "feature_repo")),
            pushgateway_url=os.getenv("PROMETHEUS_PUSHGATEWAY_URL", "http://pushgateway:9091"),
            monitoring_postgres_dsn=os.getenv("MONITORING_POSTGRES_DSN", default_pg_dsn),
            data_dir=Path(os.getenv("DATA_DIR", "data")),
            reports_dir=Path(os.getenv("REPORTS_DIR", "reports")),
        )
