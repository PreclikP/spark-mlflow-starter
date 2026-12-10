-- Creates the monitoring database alongside the default `mlflow` database.
CREATE DATABASE mlops_monitoring;

\connect mlops_monitoring;

CREATE TABLE IF NOT EXISTS drift_runs (
    id SERIAL PRIMARY KEY,
    evaluated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    batch_name TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT,
    dataset_drift_detected BOOLEAN NOT NULL,
    drifted_features_share DOUBLE PRECISION NOT NULL,
    max_feature_psi DOUBLE PRECISION NOT NULL,
    prediction_drift_score DOUBLE PRECISION NOT NULL,
    enps_missing_ratio DOUBLE PRECISION NOT NULL,
    daily_hours_mean DOUBLE PRECISION NOT NULL,
    mean_predicted_prob DOUBLE PRECISION NOT NULL,
    report_path TEXT
);
