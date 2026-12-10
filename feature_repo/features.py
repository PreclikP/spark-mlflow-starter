"""Feast Feature Store definitions for CorpTech Employee Churn (Milestone 1).

TODO (Student Deliverable):
1. Define the `emp_id` `Entity` (`join_keys=["emp_id"]`).
2. Define a `FileSource` pointing to `OFFLINE_FEATURES_URI` in MinIO:
   - `timestamp_field="event_timestamp"`
   - `created_timestamp_column="created_timestamp"`
   - `s3_endpoint_override=S3_ENDPOINT_URL`
3. Define a `FeatureView` (`name="employee_churn_features"`, `online=True`) exposing:
   - Rolling 7d and 30d behavioral features (`avg_daily_hours_7d`, `avg_daily_hours_30d`,
     `overtime_days_7d`, `weekend_work_days_30d`, `avg_billable_ratio_30d`)
   - Profile & survey attributes (`department`, `seniority_level`, `work_mode`,
     `compa_ratio`, `tenure_years`, `months_since_promotion`, `distance_km`,
     `daily_hours`, `enps_score`, `work_life_balance`, `compensation_fairness`,
     `manager_support`, `career_growth`)
4. Apply your definitions with `feast -c feature_repo apply` after building features.
"""

from __future__ import annotations

import os
from datetime import timedelta

# Uncomment as you implement Milestone 1:
# from feast import Entity, FeatureView, Field, FileSource
# from feast.types import Float32, Float64, Int32, Int64, String

OFFLINE_FEATURES_URI = "s3://feast-offline/features/employee_churn_features.parquet"
S3_ENDPOINT_URL = os.getenv("FEAST_S3_ENDPOINT_URL", "http://minio:9000")
DEFAULT_FEATURE_TTL = timedelta(days=365)

# TODO (Student — Milestone 1): Define Entity, FileSource, and FeatureView below.
