"""Milestone 2: Temporal training, MLflow tracking and champion promotion."""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from feast import FeatureStore
from lightgbm import LGBMClassifier
from matplotlib.figure import Figure
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import FixedThresholdClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from feature_repo.features import employee_churn_features
from src.common.config import Settings

RETENTION_SAVINGS_EUR = 13_000.0
INTERVENTION_COST_EUR = 2_000.0

TARGET = "churned_within_30d"
RANDOM_STATE = 42

ENTITY_COLUMNS = ["emp_id", "event_timestamp"]

FEATURE_COLUMNS = [field.name for field in employee_churn_features.features]

CATEGORICAL_FEATURES = [
    "department",
    "seniority_level",
    "work_mode",
]

NUMERICAL_FEATURES = [name for name in FEATURE_COLUMNS if name not in CATEGORICAL_FEATURES]


def load_training_data(
    entity_input: Path,
    feast_repo: Path,
) -> pd.DataFrame:
    """Retrieve point-in-time historical features from Feast."""

    spine = pd.read_parquet(
        entity_input,
        columns=ENTITY_COLUMNS + [TARGET],
    )

    spine["event_timestamp"] = pd.to_datetime(
        spine["event_timestamp"],
        utc=True,
    )

    if spine.duplicated(ENTITY_COLUMNS).any():
        raise ValueError("Duplicate employee timestamps.")

    store = FeatureStore(repo_path=str(feast_repo))

    feature_refs = [f"employee_churn_features:{name}" for name in FEATURE_COLUMNS]

    # Limit the size of intermediate Feast joins.
    employees = spine["emp_id"].unique()
    batch_size = 50
    batches = []

    for offset in range(0, len(employees), batch_size):
        batch_ids = employees[offset : offset + batch_size]

        entity_batch = spine.loc[spine["emp_id"].isin(batch_ids)].copy()

        historical = store.get_historical_features(
            entity_df=entity_batch,
            features=feature_refs,
        ).to_df()

        batches.append(historical)

        print(
            f"Feast employees: {min(offset + batch_size, len(employees))}/{len(employees)}",
            flush=True,
        )

    data = pd.concat(batches, ignore_index=True)

    if len(data) != len(spine):
        raise ValueError("Feast join changed the row count.")

    if data.duplicated(ENTITY_COLUMNS).any():
        raise ValueError("Feast join produced duplicates.")

    expected_keys = pd.MultiIndex.from_frame(spine[ENTITY_COLUMNS])
    actual_keys = pd.MultiIndex.from_frame(data[ENTITY_COLUMNS])

    if not expected_keys.difference(actual_keys).empty:
        raise ValueError("Feast join lost entity keys.")

    data["event_timestamp"] = pd.to_datetime(
        data["event_timestamp"],
        utc=True,
    )

    data = data.sort_values(["event_timestamp", "emp_id"]).reset_index(drop=True)

    print(f"Historical feature shape: {data.shape}", flush=True)

    print(
        "Missing features:",
        data[FEATURE_COLUMNS].isna().sum().to_dict(),
        flush=True,
    )

    return data


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create a stable input schema for both model families."""

    result = data[FEATURE_COLUMNS].copy()

    for name in NUMERICAL_FEATURES:
        result[name] = pd.to_numeric(
            result[name],
            errors="raise",
        ).astype("float64")

    for name in CATEGORICAL_FEATURES:
        values = result[name].astype(object)
        result[name] = values.where(
            values.notna(),
            np.nan,
        )

    return result


def temporal_split(
    data: pd.DataFrame,
    cutoff_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split observations chronologically."""

    cutoff = pd.to_datetime(cutoff_date, utc=True)

    train = data.loc[data["event_timestamp"] < cutoff].copy()

    validation = data.loc[data["event_timestamp"] >= cutoff].copy()

    if train.empty or validation.empty:
        raise ValueError("Empty temporal split.")

    if train[TARGET].nunique() != 2:
        raise ValueError("Training data must contain both classes.")

    if validation[TARGET].nunique() != 2:
        raise ValueError("Validation data must contain both classes.")

    return train, validation


def build_pipeline(model_family: str) -> Pipeline:
    """Create preprocessing and classification pipeline."""

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERICAL_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    if model_family == "logistic_regression":
        classifier = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        )

    elif model_family == "lightgbm":
        classifier = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=2,
            verbosity=-1,
        )

    else:
        raise ValueError(f"Unknown model: {model_family}")

    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", classifier),
        ]
    )


def business_profit(
    y_true: np.ndarray,
    predictions: np.ndarray,
) -> float:
    """Calculate the assignment's economic utility metric."""

    _, fp, _, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return float(tp * RETENTION_SAVINGS_EUR - fp * INTERVENTION_COST_EUR)


def optimize_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    """Select a threshold maximizing business profit."""

    thresholds = np.linspace(0.01, 1.0, 100)

    best_threshold = max(
        thresholds,
        key=lambda threshold: (
            business_profit(
                y_true,
                (probabilities >= threshold).astype(int),
            ),
            threshold,
        ),
    )

    return float(best_threshold)


def evaluate_model(
    model,
    features: pd.DataFrame,
    target: np.ndarray,
) -> dict[str, float]:
    """Calculate validation metrics and confusion matrix."""

    probabilities = model.predict_proba(features)[:, 1]
    predictions = model.predict(features)

    tn, fp, fn, tp = confusion_matrix(
        target,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "f1": float(
            f1_score(
                target,
                predictions,
                zero_division=0,
            )
        ),
        "business_profit_eur": business_profit(
            target,
            predictions,
        ),
        "true_negatives": float(tn),
        "false_positives": float(fp),
        "false_negatives": float(fn),
        "true_positives": float(tp),
    }


def log_feature_importance(
    pipeline: Pipeline,
    model_family: str,
) -> None:
    """Log the most important transformed model features."""

    preprocessing = pipeline.named_steps["preprocessing"]
    classifier = pipeline.named_steps["classifier"]

    names = preprocessing.get_feature_names_out()

    if model_family == "logistic_regression":
        importance = np.abs(classifier.coef_[0])
    else:
        importance = classifier.feature_importances_

    ranked = pd.Series(importance, index=names).nlargest(15).sort_values()

    figure = Figure(figsize=(10, 7))
    ax = figure.subplots()

    ax.barh(
        ranked.index,
        ranked.values,
    )

    ax.set_title(f"Feature importance: {model_family}")

    ax.set_xlabel("Importance")
    figure.tight_layout()

    mlflow.log_figure(
        figure,
        "feature_importance.png",
    )


def train_candidate(
    model_family: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    cutoff_date: str,
) -> dict:
    """Train, evaluate and log one candidate model."""

    cutoff = pd.to_datetime(cutoff_date, utc=True)

    # Internal chronological threshold calibration.
    calibration_start = cutoff - pd.Timedelta(days=30)

    # Avoid overlapping 30-day target windows in calibration.
    development_end = calibration_start - pd.Timedelta(days=30)

    development = train.loc[train["event_timestamp"] < development_end]

    calibration = train.loc[train["event_timestamp"] >= calibration_start]

    if development[TARGET].nunique() != 2 or calibration[TARGET].nunique() != 2:
        raise ValueError("Threshold calibration requires both classes.")

    print(f"\nTraining {model_family}...", flush=True)

    calibration_model = build_pipeline(model_family)

    calibration_model.fit(
        prepare_features(development),
        development[TARGET].to_numpy(),
    )

    calibration_probabilities = calibration_model.predict_proba(prepare_features(calibration))[:, 1]

    threshold = optimize_threshold(
        calibration[TARGET].to_numpy(),
        calibration_probabilities,
    )

    x_train = prepare_features(train)
    y_train = train[TARGET].to_numpy()

    x_validation = prepare_features(validation)
    y_validation = validation[TARGET].to_numpy()

    # Persist the selected threshold inside the model.
    model = FixedThresholdClassifier(
        estimator=build_pipeline(model_family),
        threshold=threshold,
        response_method="predict_proba",
    )

    with mlflow.start_run(run_name=model_family) as active_run:
        model.fit(x_train, y_train)

        metrics = evaluate_model(
            model,
            x_validation,
            y_validation,
        )

        fitted_pipeline = model.estimator_

        classifier_params = fitted_pipeline.named_steps["classifier"].get_params()

        mlflow.log_params(
            {
                "model_family": model_family,
                "cutoff_date": cutoff_date,
                "decision_threshold": threshold,
                "train_rows": len(train),
                "validation_rows": len(validation),
                "feature_count": len(FEATURE_COLUMNS),
                "feature_names": ",".join(FEATURE_COLUMNS),
                "random_state": RANDOM_STATE,
                "calibration_start": str(calibration_start),
                **{f"model__{key}": str(value) for key, value in classifier_params.items()},
            }
        )

        mlflow.log_metrics(metrics)

        log_feature_importance(
            fitted_pipeline,
            model_family,
        )

        input_example = x_validation.head(5).copy()

        signature = infer_signature(
            input_example,
            model.predict(input_example),
        )

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=input_example,
            serialization_format="cloudpickle",
        )

        result = {
            "model_family": model_family,
            "model_uri": model_info.model_uri,
            "run_id": active_run.info.run_id,
            "threshold": threshold,
            **metrics,
        }

    print(
        f"Finished {model_family}: {result}",
        flush=True,
    )

    return result


def promote_champion(
    candidate: dict,
    validation: pd.DataFrame,
    model_name: str,
    champion_alias: str,
) -> None:
    """Replace the champion only when the candidate improves profit."""

    client = MlflowClient()

    current_version = None

    try:
        registered_model = client.get_registered_model(model_name)

        current_version = registered_model.aliases.get(champion_alias)

    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise

    if current_version is not None:
        champion_uri = f"models:/{model_name}@{champion_alias}"

        champion = mlflow.sklearn.load_model(champion_uri)

        current_metrics = evaluate_model(
            champion,
            prepare_features(validation),
            validation[TARGET].to_numpy(),
        )

        current_profit = current_metrics["business_profit_eur"]

        print(
            f"Current champion profit: {current_profit:,.2f} EUR",
            flush=True,
        )

        if candidate["business_profit_eur"] <= current_profit:
            print(
                "Champion retained: candidate did not improve profit.",
                flush=True,
            )
            return

    version = mlflow.register_model(
        model_uri=candidate["model_uri"],
        name=model_name,
    )

    client.set_registered_model_alias(
        name=model_name,
        alias=champion_alias,
        version=version.version,
    )

    client.set_model_version_tag(
        model_name,
        version.version,
        "model_family",
        candidate["model_family"],
    )

    client.set_model_version_tag(
        model_name,
        version.version,
        "business_profit_eur",
        str(candidate["business_profit_eur"]),
    )

    print(
        f"CHAMPION PROMOTED: {model_name} version {version.version}",
        flush=True,
    )

    print(
        f"Production URI: models:/{model_name}@{champion_alias}",
        flush=True,
    )


def run(
    entity_input: Path,
    feast_repo: Path,
    experiment_name: str,
    model_name: str,
    champion_alias: str,
    cutoff_date: str,
) -> None:
    """Execute the complete Milestone 2 training pipeline."""

    settings = Settings.from_env()

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    mlflow.set_experiment(experiment_name)

    print(
        "Loading historical Feast features...",
        flush=True,
    )

    data = load_training_data(
        entity_input,
        feast_repo,
    )

    train, validation = temporal_split(
        data,
        cutoff_date,
    )

    for name, split in [
        ("TRAIN", train),
        ("VALIDATION", validation),
    ]:
        print(
            f"{name}: {len(split):,} rows | "
            f"positives={int(split[TARGET].sum()):,} | "
            f"churn={split[TARGET].mean():.2%}",
            flush=True,
        )

    results = [
        train_candidate(
            family,
            train,
            validation,
            cutoff_date,
        )
        for family in [
            "logistic_regression",
            "lightgbm",
        ]
    ]

    comparison = pd.DataFrame(results)

    print("\nMODEL COMPARISON:", flush=True)

    print(
        comparison[
            [
                "model_family",
                "threshold",
                "roc_auc",
                "f1",
                "business_profit_eur",
                "true_positives",
                "false_positives",
            ]
        ].to_string(index=False),
        flush=True,
    )

    best = max(
        results,
        key=lambda result: (
            result["business_profit_eur"],
            result["roc_auc"],
        ),
    )

    promote_champion(
        best,
        validation,
        model_name,
        champion_alias,
    )

    print(
        "Milestone 2 training completed successfully.",
        flush=True,
    )


def parse_args() -> argparse.Namespace:

    settings = Settings.from_env()

    parser = argparse.ArgumentParser(description="Train churn models and promote champion.")

    parser.add_argument(
        "--entity-input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
    )

    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=settings.feast_repo_path,
    )

    parser.add_argument(
        "--experiment-name",
        default="corptech-employee-churn",
    )

    parser.add_argument(
        "--model-name",
        default=settings.mlflow_model_name,
    )

    parser.add_argument(
        "--champion-alias",
        default=settings.mlflow_champion_alias,
    )

    parser.add_argument(
        "--cutoff-date",
        default="2026-05-15",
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
