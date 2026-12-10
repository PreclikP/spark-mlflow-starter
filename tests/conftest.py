"""Pytest fixtures for seeder and infrastructure tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture()
def sample_landing_dir(tmp_path: Path) -> Path:
    """Create a minimal synthetic CorpTech landing zone matching spark-lakehouse-starter."""
    landing = tmp_path / "landing"
    emp_dir = landing / "employees"
    ts_dir = landing / "timesheets"
    survey_dir = landing / "employee_surveys"

    employees = [
        ("EMP_0001", "Engineering", "Senior", 75.0, "2022-03-01", "2024-06-01", "Hybrid", 18.5, ""),
        ("EMP_0002", "Data", "Mid", 56.0, "2023-07-15", "2025-01-10", "Remote", 4.0, "2026-07-18"),
        ("EMP_0003", "Consulting", "Lead", 94.0, "2020-02-01", "2023-09-01", "Onsite", 32.0, ""),
        ("EMP_0004", "Sales", "Junior", 39.0, "2025-01-10", "2025-01-10", "Hybrid", 12.0, ""),
    ]

    sample_dates = [
        "2026-01-12",
        "2026-03-16",
        "2026-05-18",
        "2026-06-22",
        "2026-07-06",
        "2026-07-07",
        "2026-07-08",
        "2026-07-09",
        "2026-07-10",
    ]

    for date_str in sample_dates:
        emp_rows = []
        ts_rows = []
        for idx, (emp_id, dept, sen, rate, hire, promo, mode, dist, term_dt) in enumerate(
            employees, start=1
        ):
            is_active = not (term_dt and date_str >= term_dt)
            emp_rows.append(
                {
                    "emp_id": emp_id,
                    "full_name": f"Employee {idx}",
                    "department": dept,
                    "role": f"{sen} Specialist",
                    "seniority_level": sen,
                    "hourly_rate_eur": rate,
                    "hire_date": hire,
                    "last_promotion_date": promo,
                    "work_mode": mode,
                    "distance_km": dist,
                    "manager_id": "EMP_0003",
                    "is_active": is_active,
                    "termination_date": term_dt,
                    "churn_type": "voluntary" if term_dt and not is_active else "",
                    "snapshot_date": date_str,
                }
            )
            ts_rows.append(
                {
                    "ts_id": f"TS_{date_str}_{emp_id}",
                    "emp_id": emp_id,
                    "project_id": "PRJ_0001" if idx % 2 == 1 else None,
                    "work_date": date_str,
                    "hours": 7.5 + 0.5 * idx,
                }
            )
        # Inject an invalid duplicate/out-of-range row to verify landing cleaner handles it
        ts_rows.append(
            {
                "ts_id": f"TS_{date_str}_INVALID",
                "emp_id": "EMP_0001",
                "project_id": "PRJ_0001",
                "work_date": date_str,
                "hours": 30.0,
            }
        )

        emp_part = emp_dir / f"date={date_str}"
        emp_part.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(emp_rows).to_csv(emp_part / "part-000.csv", index=False)

        ts_part = ts_dir / f"date={date_str}"
        ts_part.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(ts_rows).to_parquet(ts_part / "part-000.parquet", index=False)

    survey_part = survey_dir / "date=2026-01-12"
    survey_part.mkdir(parents=True, exist_ok=True)
    with (survey_part / "part-000.jsonl").open("w", encoding="utf-8") as handle:
        for idx, (emp_id, *_) in enumerate(employees, start=1):
            payload = {
                "survey_id": f"SRV_{emp_id}_W1",
                "emp_id": emp_id,
                "submitted_at": "2026-01-12T10:00:00Z",
                "enps_score": 5 + idx,
                "overall_comment": "Steady workload.",
                "answers": [
                    {"question_id": "Q02", "dimension": "work_life_balance", "numeric_score": 4},
                    {
                        "question_id": "Q03",
                        "dimension": "compensation_fairness",
                        "numeric_score": 3,
                    },
                    {"question_id": "Q04", "dimension": "manager_support", "numeric_score": 4},
                    {"question_id": "Q05", "dimension": "career_growth", "numeric_score": 4},
                ],
            }
            handle.write(json.dumps(payload) + "\n")

    return landing
