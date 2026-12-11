"""Milestone 2: Leak-free training via Feast, MLflow tracking & @champion promotion.

TODO (Student Deliverable):
1. Load the labeled entity spine `(emp_id, event_timestamp, churned_within_30d)`
   from `--entity-input` (`data/raw_T0_train.parquet`).
2. Pull point-in-time-correct training features via `FeatureStore.get_historical_features(...)`.
3. Split strictly by time using `--cutoff-date` (e.g. train < cutoff, val >= cutoff)
   — NEVER use random `train_test_split` on temporal employee data!
4. Train candidate models explored in `notebooks/sandbox.ipynb` (e.g., Logistic Regression
   baseline vs. LightGBM classifier inside a scikit-learn preprocessing `Pipeline`).
   Note: The real 200-day Cloudflare R2 dataset has an imbalanced ~1–2% 30-day churn rate,
   so consider `class_weight="balanced"` / `scale_pos_weight` and decision-threshold tuning
   for `business_profit_eur`.
5. Evaluate on the temporal validation set:
   - `roc_auc`
   - `f1`
   - `business_profit_eur` (`TP * 13_000 - FP * 2_000`, assuming EUR 15,000 replacement cost
     saved per retained churner minus EUR 2,000 retention incentive per flagged employee).
6. Log parameters, metrics, a feature-importance Matplotlib PNG artifact, and model
   input/output signature (`mlflow.models.infer_signature`) to MLflow.
7. Compare candidate against the current `models:/<model_name>@<champion_alias>` (if one
   exists); if better (e.g., higher `business_profit_eur` or `roc_auc`), register the new
   version and move the `@champion` alias via `MlflowClient().set_registered_model_alias(...)`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.common.config import Settings

RETENTION_SAVINGS_EUR = 13_000.0  # 15,000 replacement cost avoided - 2,000 intervention cost
INTERVENTION_COST_EUR = 2_000.0


def run(
    entity_input: Path,
    feast_repo: Path,
    experiment_name: str,
    model_name: str,
    champion_alias: str,
    cutoff_date: str,
) -> None:
    """Train model using Feast historical features and promote @champion in MLflow."""
    # TODO (Student — Milestone 2): Implement Feast historical join, temporal split,
    # model training, MLflow logging, and automated @champion promotion.
    raise NotImplementedError(
        "TODO (Milestone 2): Implement Feast training, MLflow logging, and @champion promotion."
    )


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="Train churn model via Feast & register @champion in MLflow."
    )
    parser.add_argument(
        "--entity-input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Path to labeled T0 entity dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=settings.feast_repo_path,
        help="Path to Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--experiment-name",
        default="corptech-employee-churn",
        help="MLflow experiment name (default: corptech-employee-churn).",
    )
    parser.add_argument(
        "--model-name",
        default=settings.mlflow_model_name,
        help=f"MLflow registered model name (default: {settings.mlflow_model_name}).",
    )
    parser.add_argument(
        "--champion-alias",
        default=settings.mlflow_champion_alias,
        help=f"MLflow alias for production model (default: {settings.mlflow_champion_alias}).",
    )
    parser.add_argument(
        "--cutoff-date",
        default="2026-05-15",
        help="Temporal train/validation cutoff date YYYY-MM-DD (default: 2026-05-15).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        entity_input=args.entity_input,
        feast_repo=args.feast_repo,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        champion_alias=args.champion_alias,
        cutoff_date=args.cutoff_date,
    )
