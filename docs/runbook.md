# Operations Runbook

> **Instructions:** Keep this runbook updated with verified commands, troubleshooting notes, and port/credential references for operating the local MLOps stack.

---

## 1. Prerequisites & First Boot

- **Required:** Docker Desktop (with Docker Compose v2)
- **Optional (local linting / tests without Docker):** [`uv`](https://docs.astral.sh/uv/)

1. Create `.env` from the example template:
   ```bash
   cp .env.example .env
   ```
2. Build and start all services:
   ```bash
   make up
   # Windows PowerShell:
   .\scripts\run.ps1 -Task up
   ```
3. Verify all containers are running / healthy (`minio-init` should exit `0`):
   ```bash
   docker compose ps
   ```

---

## 2. Downloading & Seeding Datasets (`T0`, `T1`, `T2`)

### Primary: Cloudflare R2 Landing Dataset (same bucket as `spark-lakehouse-starter`)
1. Populate `R2_ACCOUNT_ID`, `R2_BUCKET_NAME`, `R2_PREFIX=course-2026/archives`, `R2_STUDENT_ACCESS_KEY_ID`, and `R2_STUDENT_SECRET_ACCESS_KEY` in `.env` (or pass `--url` / set `DATASET_DOWNLOAD_URL`).
2. Download & verify checksums into `./data/landing`:
   ```bash
   ./scripts/download_data.sh
   # Windows PowerShell: .\scripts\download_data.ps1
   # Verify existing files only: ./scripts/download_data.sh --verify-only
   ```
3. Build `data/raw_T0_train.parquet`, `data/raw_T1_prod_normal.parquet`, and `data/raw_T2_prod_drift.parquet` (auto-downloads from R2 if `./data/landing` is empty and `.env` is configured):
   ```bash
   make seed-data
   # PowerShell: .\scripts\run.ps1 -Task seed-data
   ```

### Optional Fallbacks: Custom Landing Path or Offline Synthetic Demo
```bash
# Convert an already-downloaded landing directory from another path:
uv run python scripts/seed_data.py --from-landing ../spark-lakehouse-starter/data/landing

# Offline synthetic dataset when Cloudflare R2 credentials are not set:
make seed-data-synthetic
# PowerShell: .\scripts\run.ps1 -Task seed-data-synthetic
```

---

## 3. Running Milestones 1–4

```bash
# Milestone 1: Compute PySpark features & materialize Feast (MinIO + Redis)
make build-features

# Milestone 2: Train & register @champion model in MLflow
make train

# Milestone 3: Score T1_normal and T2_drift via models:/corptech_employee_churn@champion
make infer

# Milestone 4: Run Evidently AI drift checks -> Prometheus Pushgateway & Postgres
make monitor
```

*(On Windows without GNU `make`, substitute `.\scripts\run.ps1 -Task <task>`.)*

---

## 4. Service Endpoints & Default Credentials

| Service | URL | Default Credentials |
| :--- | :--- | :--- |
| JupyterLab | `http://localhost:8888` | Token disabled (local dev) |
| Spark UI *(active job)* | `http://localhost:4040` | — |
| MLflow UI | `http://localhost:5000` (or `http://localhost:5001` with port override) | — |
| MinIO Console | `http://localhost:9001` | `minioadmin` / `minioadmin` |
| Prometheus | `http://localhost:9090` | — |
| Pushgateway | `http://localhost:9091` | — |
| Grafana | `http://localhost:3000` | `admin` / `admin` |

---

## 5. Verification & Troubleshooting

See [**`docs/SANITY_CHECKS.md`**](./SANITY_CHECKS.md) for expected row counts, class balance numbers, Feast/MLflow verification steps, and Grafana drift benchmarks across `T0`, `T1`, and `T2`.

```bash
# Run unit tests
make test

# Run Ruff lint & format checks
make lint

# Inspect Grafana or MLflow logs
docker compose logs -f grafana mlflow
```

<!-- TODO (Student): Add notes on any port conflicts, Feast S3 registry debugging, or Grafana alert reload steps you encountered. -->

### macOS Port Conflict (MLflow)

On macOS, port 5000 may already be occupied by Control Center
or AirPlay Receiver.

Check port availability:

```bash
lsof -nP -iTCP:5000 -sTCP:LISTEN
lsof -nP -iTCP:5001 -sTCP:LISTEN
```

If port 5001 is available, set the following value in `.env`:

```dotenv
MLFLOW_PORT=5001
```

Restart the stack:

```bash
make up
```

MLflow is then available at http://localhost:5001.
Internal container communication continues to use port 5000.

### Cloudflare R2 Configuration

The verified dataset prefix for the student archive is:

```dotenv
R2_PREFIX=course-2026/archives
```

If R2 credentials were added to `.env` after the Spark container
was created, recreate the container to reload the environment:

```bash
docker compose up -d --no-deps --force-recreate spark-jupyter
```

Download and prepare the datasets:

```bash
make download-data
make seed-data
```

Verified results:

| Dataset | Rows |
| :--- | ---: |
| T0 train | 211,051 |
| T1 normal | 20,781 |
| T2 drift | 20,781 |

The student dataset ends on 2026-07-19. T2 is derived from T1
by shifting timestamps by 31 days and injecting artificial drift.

Never commit `.env` or Cloudflare R2 credentials.

### Milestone 1 Verification

Run the complete feature engineering pipeline:

```bash
make build-features
```

Expected successful output:

- Offline features written to MinIO.
- Feature table shape: (211051, 24).
- Feast definitions applied.
- Redis materialization completed.
- Historical feature retrieval: OK.
- Point-in-time verification: OK.
- Online feature retrieval: OK.

To rebuild offline features without synchronizing Feast:

```bash
docker compose exec -T spark-jupyter \
  python src/01_build_features.py --skip-materialize
```

To synchronize Feast using an existing offline feature table:

```bash
docker compose exec -T spark-jupyter python - <<'PY'
from importlib import import_module
from pathlib import Path

module = import_module("src.01_build_features")
module.sync_feast(
    input_path=Path("data/raw_T0_train.parquet"),
    feast_repo=Path("feature_repo"),
)
PY
```

### Local Resource Configuration

The stack was successfully tested on an Intel MacBook
with 8 GB of physical RAM using:

- Docker CPU limit: 6
- Docker memory limit: 5 GiB
- Docker swap: 2 GiB

Monitor resource consumption during Spark processing:

```bash
docker stats --no-stream
```

### Stopping and Restarting the Stack

Stop containers while preserving persistent data:

```bash
docker compose stop
```

Restart:

```bash
make up
```

Avoid `docker compose down -v` unless persistent Docker
volumes should intentionally be deleted.

### Automated Quality Checks

```bash
make test
make lint
```

Milestone 1 validation results:

- 27 automated tests passed.
- Ruff lint passed.
- All 17 Python files passed formatting checks.

### Milestone 2: Model Training and Registration

Complete Milestone 1 before training:

```bash
make build-features
make train
```

If the existing Feast features and registry are intact,
rebuilding Milestone 1 is not necessary.

Expected training dataset:

- Historical observations: 211,051.
- Registered features: 18.
- Training observations: 158,434.
- Validation observations: 52,617.
- Temporal cutoff: 2026-05-15.

Expected validation results for the verified student dataset:

| Model | ROC AUC | F1 | Business Profit (EUR) |
| :--- | ---: | ---: | ---: |
| Logistic Regression | 0.858398 | 0.148208 | 941,000 |
| LightGBM | 0.809117 | 0.257752 | 1,825,000 |

The training pipeline registers the best candidate
when no champion exists. An existing champion is
replaced only when the new candidate improves
validation business profit.

### Milestone 2: Low-Memory Training

On the tested Intel MacBook with 8 GB of physical RAM,
Docker had approximately 4.783 GiB available.

During the initial training run, both models and their
artifacts were saved successfully, but an MLflow worker
terminated during model registration.

The client reported:

`RemoteDisconnected: Remote end closed connection without response`

The MLflow container remained healthy and its restart
count was zero. The exact cause was not confirmed,
although memory pressure was suspected.

Temporarily stop monitoring services and limit
numerical computation threads:

```bash
docker compose stop grafana prometheus pushgateway

docker compose exec -T \
  -e OMP_NUM_THREADS=2 \
  -e OPENBLAS_NUM_THREADS=2 \
  -e MKL_NUM_THREADS=2 \
  spark-jupyter python -u src/02_train_model.py
```

This configuration was used successfully for the
subsequent complete training run and notebook execution.

Inspect the MLflow logs and resource consumption
if registration fails:

```bash
docker compose ps -a
docker compose logs --tail=100 mlflow
docker compose logs --tail=50 postgres
docker stats --no-stream
```

If both candidate models have already been logged,
their existing MLflow model URIs can be used to
recover registration without retraining.

Verify existing registered versions and aliases
before performing manual recovery.

Do not overwrite an existing champion without
comparing its validation metrics.

Restore monitoring services before Milestone 4:

```bash
docker compose start pushgateway prometheus grafana
```

### Milestone 2: Experiment Notebook

Open `notebooks/sandbox.ipynb` in JupyterLab or execute
it from the terminal:

```bash
docker compose exec -T \
  -e OMP_NUM_THREADS=2 \
  -e OPENBLAS_NUM_THREADS=2 \
  -e MKL_NUM_THREADS=2 \
  spark-jupyter jupyter nbconvert \
  --to notebook \
  --execute \
  --ExecutePreprocessor.timeout=1800 \
  --output-dir=/tmp \
  --output=m2_sandbox_executed \
  notebooks/sandbox.ipynb
```

Notebook experiments are logged separately and do not
change the production champion.

The executed notebook is stored under `/tmp` to
avoid committing generated notebook outputs.

### Milestone 2: Verify the Production Champion

```bash
docker compose exec -T spark-jupyter python - <<'PYMODEL'
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from src.common.config import Settings

settings = Settings.from_env()
mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

client = MlflowClient()

version = client.get_model_version_by_alias(
    settings.mlflow_model_name,
    settings.mlflow_champion_alias,
)

uri = (
    f"models:/{settings.mlflow_model_name}"
    f"@{settings.mlflow_champion_alias}"
)

model = mlflow.sklearn.load_model(uri)

print("Champion version:", version.version)
print("Model URI:", uri)
print("Model type:", type(model).__name__)
PYMODEL
```

The registered model was successfully loaded as a
FixedThresholdClassifier containing the preprocessing
pipeline, LightGBM classifier and decision threshold.

### Milestone 2: Quality Checks

```bash
make test
make lint
```

Verified results:

- 36 automated tests passed.
- 10 new Milestone 2 tests passed.
- Ruff lint passed.
- All 18 Python files passed formatting checks.
- Notebook format and execution passed.
- Automatic initial promotion verified in an isolated registry entry.
- Production champion remained unchanged.

### Milestone 3: Batch Inference

Prerequisites:

- Raw T0, T1 and T2 Parquet datasets.
- Running Spark Jupyter, MLflow and artifact storage.
- A registered champion model from Milestone 2.

Run inference for both production batches:

```bash
make infer
```

On memory-constrained systems, numerical computation
threads can be limited as follows:

```bash
docker compose exec -T \
  -e OMP_NUM_THREADS=2 \
  -e OPENBLAS_NUM_THREADS=2 \
  -e MKL_NUM_THREADS=2 \
  spark-jupyter python -u src/03_batch_inference.py \
  --input data/raw_T1_prod_normal.parquet \
  --output data/predictions_T1_normal.parquet \
  --batch-name T1_normal

docker compose exec -T \
  -e OMP_NUM_THREADS=2 \
  -e OPENBLAS_NUM_THREADS=2 \
  -e MKL_NUM_THREADS=2 \
  spark-jupyter python -u src/03_batch_inference.py \
  --input data/raw_T2_prod_drift.parquet \
  --output data/predictions_T2_drift.parquet \
  --batch-name T2_drift
```

The default model URI is obtained from the environment
configuration. A different registered version can be
specified using `--model-uri`.

The default historical context is selected from the
standard input filenames.

For custom batches, preceding Parquet files can be
provided through repeatable `--history-input` arguments.

### Milestone 3: Expected Results

| Metric | T1_normal | T2_drift |
| :--- | ---: | ---: |
| Output rows | 20,781 | 20,781 |
| Output columns | 30 | 30 |
| Positive predictions | 774 | 902 |
| Mean predicted probability | 0.019818 | 0.022277 |
| Missing eNPS values | 0 | 3,117 |
| Missing predictions | 0 | 0 |

These values correspond to the verified student dataset
and local registered LightGBM champion version 1.

Check the generated files:

```bash
ls -lh data/predictions_*.parquet
```

The verified files were approximately 562 KiB for
T1_normal and 650 KiB for T2_drift.

### Milestone 3: Troubleshooting

If the champion cannot be loaded:

1. Verify that MLflow and MinIO are running.
2. Check that the registered model has a champion alias.
3. Inspect MLflow logs.
4. Verify that the model artifacts are still available.

If inference fails because of missing model features,
inspect the registered signature and input data schema.

Do not remove missing eNPS values from the exported
dataset to hide data-quality problems.

The fitted model pipeline handles missing numerical
values while preserving original values for monitoring.

### Milestone 3: Quality Checks

```bash
make test
make lint
```

Verified results:

- 47 automated tests passed.
- 12 new Milestone 3 tests passed.
- One obsolete Milestone 3 skeleton test was removed.
- Ruff lint passed.
- All 19 files passed formatting checks.
- Both production inference runs passed.
- All five rolling features independently verified.
- Original production rows and input attributes preserved.

Before running Milestone 4, restore monitoring services:

```bash
docker compose start pushgateway prometheus grafana
```
