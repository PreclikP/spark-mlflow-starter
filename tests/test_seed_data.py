"""Unit tests for `scripts/seed_data.py` time splits, schema, and drift injection."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.seed_data import (
    FEATURE_COLUMNS,
    T0_END,
    T0_START,
    T1_END,
    T1_START,
    T2_END,
    T2_START,
    TARGET_COLUMN,
    generate_datasets,
)


def test_synthetic_seed_creates_valid_splits_and_drift(tmp_path: Path) -> None:
    manifest = generate_datasets(output_dir=tmp_path, num_employees=40, seed=42)

    t0_path = tmp_path / "raw_T0_train.parquet"
    t1_path = tmp_path / "raw_T1_prod_normal.parquet"
    t2_path = tmp_path / "raw_T2_prod_drift.parquet"
    manifest_path = tmp_path / "seed_manifest.json"

    assert t0_path.is_file()
    assert t1_path.is_file()
    assert t2_path.is_file()
    assert manifest_path.is_file()
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest

    df_t0 = pd.read_parquet(t0_path)
    df_t1 = pd.read_parquet(t1_path)
    df_t2 = pd.read_parquet(t2_path)

    # Schema & target presence
    assert list(df_t0.columns) == [*FEATURE_COLUMNS, TARGET_COLUMN]
    assert list(df_t1.columns) == list(FEATURE_COLUMNS)
    assert list(df_t2.columns) == list(FEATURE_COLUMNS)
    assert TARGET_COLUMN not in df_t1.columns
    assert TARGET_COLUMN not in df_t2.columns

    # UTC timestamps and non-overlapping chronological splits
    for frame in (df_t0, df_t1, df_t2):
        assert isinstance(frame["event_timestamp"].dtype, pd.DatetimeTZDtype)
        assert str(frame["event_timestamp"].dt.tz) == "UTC"

    assert df_t0["event_timestamp"].min() >= pd.Timestamp(T0_START, tz="UTC")
    assert df_t0["event_timestamp"].max() <= pd.Timestamp(T0_END, tz="UTC")
    assert df_t1["event_timestamp"].min() >= pd.Timestamp(T1_START, tz="UTC")
    assert df_t1["event_timestamp"].max() <= pd.Timestamp(T1_END, tz="UTC")
    assert df_t2["event_timestamp"].min() >= pd.Timestamp(T2_START, tz="UTC")
    assert df_t2["event_timestamp"].max() <= pd.Timestamp(T2_END, tz="UTC")

    # T0 target values & positive rate
    assert set(df_t0[TARGET_COLUMN].unique()).issubset({0, 1})
    churn_rate = float(df_t0[TARGET_COLUMN].mean())
    assert 0.05 <= churn_rate <= 0.35

    # T2 covariate shift (+40% daily_hours) & 15% enps_score NULL bug
    hours_ratio = float(df_t2["daily_hours"].mean()) / float(df_t1["daily_hours"].mean())
    assert 1.35 <= hours_ratio <= 1.45

    assert float(df_t0["enps_score"].isna().mean()) == 0.0
    assert float(df_t1["enps_score"].isna().mean()) == 0.0
    enps_null_ratio = float(df_t2["enps_score"].isna().mean())
    assert 0.13 <= enps_null_ratio <= 0.17


def test_synthetic_seed_is_deterministic(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    generate_datasets(output_dir=dir_a, num_employees=25, seed=99)
    generate_datasets(output_dir=dir_b, num_employees=25, seed=99)

    for filename in (
        "raw_T0_train.parquet",
        "raw_T1_prod_normal.parquet",
        "raw_T2_prod_drift.parquet",
    ):
        pd.testing.assert_frame_equal(
            pd.read_parquet(dir_a / filename),
            pd.read_parquet(dir_b / filename),
        )


def test_from_landing_converter_produces_matching_schema_and_drift(
    tmp_path: Path, sample_landing_dir: Path
) -> None:
    out_dir = tmp_path / "out"
    manifest = generate_datasets(output_dir=out_dir, from_landing=sample_landing_dir, seed=42)

    assert manifest["mode"] == "from_landing"

    df_t0 = pd.read_parquet(out_dir / "raw_T0_train.parquet")
    df_t1 = pd.read_parquet(out_dir / "raw_T1_prod_normal.parquet")
    df_t2 = pd.read_parquet(out_dir / "raw_T2_prod_drift.parquet")

    assert list(df_t0.columns) == [*FEATURE_COLUMNS, TARGET_COLUMN]
    assert list(df_t1.columns) == list(FEATURE_COLUMNS)
    assert list(df_t2.columns) == list(FEATURE_COLUMNS)

    # T0 captures positive churn signal from EMP_0002 termination_date (2026-07-18) on 2026-06-22
    assert df_t0[TARGET_COLUMN].sum() >= 1

    hours_ratio = float(df_t2["daily_hours"].mean()) / float(df_t1["daily_hours"].mean())
    assert 1.35 <= hours_ratio <= 1.45

    enps_null_ratio = float(df_t2["enps_score"].isna().mean())
    assert 0.12 <= enps_null_ratio <= 0.18
