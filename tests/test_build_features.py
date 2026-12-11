"""Tests for Milestone 1 feature engineering."""

from datetime import datetime, timedelta
from importlib import import_module

import pytest
from pyspark.sql import SparkSession

from feature_repo.features import employee_churn_features

module = import_module("src.01_build_features")


@pytest.fixture(scope="module")
def spark():
    session = (
        SparkSession.builder.appName("FeatureEngineeringTests")
        .master("local[2]")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )

    yield session

    session.stop()


def test_rolling_features(spark):
    start = datetime(2026, 1, 1)

    rows = [
        (
            "EMP_A",
            start + timedelta(days=i),
            10.0 if i == 0 else 2.0,
            1 if i in (0, 6) else 0,
            1.0 if i == 0 else 0.5,
        )
        for i in range(31)
    ]

    rows.append(("EMP_B", start, 12.0, 0, 1.0))

    df = spark.createDataFrame(
        rows,
        [
            "emp_id",
            "event_timestamp",
            "daily_hours",
            "is_weekend_work",
            "billable_ratio",
        ],
    )

    result = module.compute_rolling_features(df)

    assert result.count() == 32

    employee_a = result.filter("emp_id = 'EMP_A'").orderBy("event_timestamp").collect()

    # No future observations in the first window.
    assert employee_a[0].avg_daily_hours_7d == 10.0
    assert employee_a[0].overtime_days_7d == 1

    # Seven-day rolling window.
    assert employee_a[6].avg_daily_hours_7d == pytest.approx(22 / 7)
    assert employee_a[7].avg_daily_hours_7d == 2.0
    assert employee_a[7].overtime_days_7d == 0

    # Thirty-day rolling window.
    assert employee_a[29].avg_daily_hours_30d == pytest.approx(68 / 30)
    assert employee_a[30].avg_daily_hours_30d == 2.0

    # Weekend work and billable ratio.
    assert employee_a[29].weekend_work_days_30d == 2
    assert employee_a[30].weekend_work_days_30d == 1
    assert employee_a[30].avg_billable_ratio_30d == 0.5

    assert employee_a[0].created_timestamp is not None

    # Features must be isolated by employee.
    employee_b = result.filter("emp_id = 'EMP_B'").first()

    assert employee_b.avg_daily_hours_7d == 12.0
    assert employee_b.overtime_days_7d == 1


def test_feast_feature_view():
    names = {field.name for field in employee_churn_features.features}

    assert len(names) == 18

    assert {
        "avg_daily_hours_7d",
        "avg_daily_hours_30d",
        "overtime_days_7d",
        "weekend_work_days_30d",
        "avg_billable_ratio_30d",
        "enps_score",
    }.issubset(names)

    assert "emp_id" not in names
    assert "churned_within_30d" not in names
    assert employee_churn_features.online is True
