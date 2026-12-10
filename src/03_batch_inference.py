"""Milestone 3: Decoupled batch inference using MLflow Registry (@champion).

TODO (Student Deliverable):
1. Remain completely decoupled from `02_train_model.py` (no hardcoded model file paths or
   training hyperparameters — load purely from MLflow Model Registry via `--model-uri`).
2. Read the production batch (`--input`, e.g., `raw_T1_prod_normal.parquet` or
   `raw_T2_prod_drift.parquet`) and compute/enrich the exact inference feature columns
   expected by the registered model signature.
3. Load the `@champion` model (`mlflow.pyfunc.load_model` or `mlflow.sklearn.load_model` /
   `mlflow.lightgbm.load_model`) using `--model-uri`.
4. Generate `prediction` (`int`, 0/1) and `prediction_proba` (`float`, churn probability)
   plus `batch_name` and `model_uri` metadata columns.
5. Save the scored DataFrame (preserving monitored input features such as `daily_hours`,
   `enps_score`, `compa_ratio`, `work_life_balance`, etc.) to `--output` Parquet for
   Milestone 4 drift monitoring.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.common.config import Settings


def run(
    input_path: Path,
    output_path: Path,
    batch_name: str,
    model_uri: str,
) -> None:
    """Score a production batch using the @champion model from MLflow Registry."""
    # TODO (Student — Milestone 3): Load @champion model from MLflow Registry and write
    # predictions + probabilities to `output_path`.
    raise NotImplementedError(
        "TODO (Milestone 3): Implement decoupled batch inference from MLflow @champion."
    )


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    default_uri = f"models:/{settings.mlflow_model_name}@{settings.mlflow_champion_alias}"
    parser = argparse.ArgumentParser(description="Run batch inference via MLflow @champion.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input production batch Parquet (e.g. data/raw_T1_prod_normal.parquet).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output predictions Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Logical batch identifier (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--model-uri",
        default=default_uri,
        help=f"MLflow Model Registry URI (default: {default_uri}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_path=args.output,
        batch_name=args.batch_name,
        model_uri=args.model_uri,
    )
