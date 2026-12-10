"""Milestone 4: Evidently drift detection -> Prometheus Pushgateway & Postgres/Grafana.

TODO (Student Deliverable):
1. Load the reference dataset (`--reference`, e.g. `data/raw_T0_train.parquet` or a
   scored T0 reference file) and the current production predictions (`--current`, e.g.
   `data/predictions_T1_normal.parquet` or `data/predictions_T2_drift.parquet`).
2. Align monitored columns (e.g. `daily_hours`, `enps_score`, `compa_ratio`,
   `tenure_years`, `months_since_promotion`, `distance_km`, `billable_ratio`,
   `work_life_balance`, `compensation_fairness`, `manager_support`, `career_growth`,
   plus `prediction_proba` when available in both frames).
3. Run Evidently 0.7 (`evidently==0.7.23`) drift analysis:
       from evidently import Report
       from evidently.metrics import MissingValueCount, ValueDrift
       from evidently.presets import DataDriftPreset

       report = Report([DataDriftPreset(method="psi"), ...], include_tests=True)
       snapshot = report.run(reference_data=ref_df, current_data=curr_df)
       result = snapshot.dict()
   Save an interactive HTML report to `--html-report` via `snapshot.save_html(...)`.
4. Extract key summary and per-feature metrics from `result["metrics"]`:
   - `drifted_features_share` (`DriftedColumnsCount` -> `value["share"]`)
   - `dataset_drift_detected` (`1.0` if `drifted_features_share >= 0.3`
     or prediction PSI >= 0.2, else `0.0`)
   - Per-feature PSI (`ValueDrift` where `config["column"] == feature`)
   - `prediction_drift_score` (PSI on `prediction_proba`, or `0.0` if omitted)
   - `enps_missing_ratio` (`curr_df["enps_score"].isna().mean()`)
   - `daily_hours_mean` (`curr_df["daily_hours"].mean()`)
   - `mean_predicted_prob` (`curr_df["prediction_proba"].mean()`)
5. Push gauges to Prometheus Pushgateway (`Settings.from_env().pushgateway_url`,
   job=`PUSHGATEWAY_JOB_NAME`, grouping_key=`{"batch": batch_name}`) using the exact
   metric names in `src.common.config`:
   - `METRIC_DATA_DRIFT_PSI` (`labels=["feature"]`)
   - `METRIC_DATASET_DRIFT_SHARE`
   - `METRIC_DATASET_DRIFT_DETECTED`
   - `METRIC_PREDICTION_DRIFT_SCORE`
   - `METRIC_MISSING_VALUE_RATIO` (`labels=["feature"]`)
   - `METRIC_MEAN_PREDICTED_PROB`
6. Insert one row per batch run into Postgres `mlops_monitoring.drift_runs`
   (`batch_name`, `model_name`, `model_version`, `dataset_drift_detected`,
   `drifted_features_share`, `max_feature_psi`, `prediction_drift_score`,
   `enps_missing_ratio`, `daily_hours_mean`, `mean_predicted_prob`, `report_path`)
   so Grafana (`http://localhost:3000`) renders live gauges, alerts, and run history.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.common.config import (  # noqa: F401
    METRIC_DATA_DRIFT_PSI,
    METRIC_DATASET_DRIFT_DETECTED,
    METRIC_DATASET_DRIFT_SHARE,
    METRIC_MEAN_PREDICTED_PROB,
    METRIC_MISSING_VALUE_RATIO,
    METRIC_PREDICTION_DRIFT_SCORE,
    PUSHGATEWAY_JOB_NAME,
    Settings,
)


def run(
    reference_path: Path,
    current_path: Path,
    batch_name: str,
    html_report_path: Path | None = None,
) -> None:
    """Compute data/prediction drift with Evidently and publish to Prometheus + Postgres."""
    # TODO (Student — Milestone 4): Implement Evidently drift report, Pushgateway export,
    # and Postgres `drift_runs` persistence.
    raise NotImplementedError(
        "TODO (Milestone 4): Implement Evidently drift analysis and Prometheus/Postgres push."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate data & prediction drift with Evidently AI."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Reference dataset Parquet (e.g. data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--current",
        type=Path,
        required=True,
        help="Current scored production batch Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Batch label shown in Grafana and Postgres (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--html-report",
        type=Path,
        default=None,
        help="Optional HTML report path (e.g. reports/drift_T1_normal.html).",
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
