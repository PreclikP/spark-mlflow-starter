# CorpTech Employee Churn — Spark & MLOps Stack (Starter)

Student starter repository for the **End-to-End MLOps with Apache Spark, Feast, MLflow, Evidently, Prometheus & Grafana** course project. This project extends the **CorpTech Consulting Employee Churn** domain from [`spark-lakehouse-starter`](https://github.com/smoothgrinder/spark-lakehouse-starter) into a full production ML lifecycle.

- **Assignment Specification:** [`docs/STUDENT_ASSIGNMENT.md`](./docs/STUDENT_ASSIGNMENT.md)
- **Architecture Design Template (Student Deliverable):** [`docs/architecture.md`](./docs/architecture.md)
- **Operations Runbook (Student Deliverable):** [`docs/runbook.md`](./docs/runbook.md)

---

## Local Stack Architecture

| Component | Technology | Purpose | Local URL / Port |
| :--- | :--- | :--- | :--- |
| **Compute & Lab** | PySpark 3.5.5 + JupyterLab | Feature engineering, training, batch scoring | [`http://localhost:8888`](http://localhost:8888) *(Spark UI: `:4040`)* |
| **Object Storage** | MinIO (S3-compatible) | Offline Feature Store (`feast-offline`) & MLflow artifacts (`mlflow`) | [`http://localhost:9001`](http://localhost:9001) *(`minioadmin` / `minioadmin`)* |
| **Feature Store** | Feast (`file` + MinIO + Redis) | Point-in-time joins, feature registry, online cache | Redis `localhost:6379` |
| **Model Registry** | MLflow 2.22.5 + Postgres | Experiment tracking, signatures, `@champion` alias | [`http://localhost:5000`](http://localhost:5000) |
| **Metrics Sink** | Prometheus + Pushgateway | Batch drift gauge ingestion & scraping | [`http://localhost:9090`](http://localhost:9090) *(Pushgateway: `:9091`)* |
| **Observability UI** | Grafana 11.5.2 + Postgres | Pre-provisioned drift dashboard & visual alert rules | [`http://localhost:3000`](http://localhost:3000) *(`admin` / `admin`)* |

---

## Repository Layout

```text
spark-mlflow-starter/
├── .github/workflows/ci.yml      # Ruff, uv lock, pytest, Gitleaks, Semgrep, Trivy CI
├── docker-compose.yml            # Full local MLOps stack (pinned container tags)
├── Makefile                      # GNU make targets (up, seed-data, train, infer, monitor, test)
├── pyproject.toml                # Python 3.11+ dependencies (PySpark, Feast, MLflow, Evidently, LightGBM)
├── uv.lock                       # Reproducible dependency lockfile
├── docker/
│   ├── mlflow/Dockerfile         # MLflow server image with psycopg2 + boto3
│   └── spark-jupyter/Dockerfile  # PySpark + JupyterLab + LightGBM + Hadoop-AWS JARs
├── infra/
│   ├── minio/init-buckets.sh     # Creates `feast-offline` and `mlflow` buckets
│   ├── postgres/init-databases.sql # Creates `mlops_monitoring.drift_runs` table
│   ├── prometheus/prometheus.yml # Scrapes Pushgateway (`honor_labels: true`)
│   └── grafana/                  # Provisioned datasources, alert rules, and dashboard
├── feature_repo/
│   ├── feature_store.yaml        # MinIO S3 offline + Redis online configuration
│   └── features.py               # TODO (Milestone 1): Entity, FileSource, FeatureView
├── scripts/
│   ├── seed_data.py              # Generates T0/T1/T2 Parquet splits (or converts --from-landing)
│   └── run.ps1                   # Windows PowerShell equivalent of Makefile targets
├── src/
│   ├── common/                   # Shared `Settings` constants and S3A-ready `SparkSession`
│   ├── 01_build_features.py      # TODO (Milestone 1): PySpark Window features + Feast sync
│   ├── 02_train_model.py         # TODO (Milestone 2): Feast join, temporal split, MLflow @champion
│   ├── 03_batch_inference.py     # TODO (Milestone 3): Decoupled inference via models:/...@champion
│   └── 04_drift_monitoring.py    # TODO (Milestone 4): Evidently AI -> Pushgateway & Postgres
├── notebooks/
│   └── sandbox.ipynb             # Starter notebook for Milestone 2 experimentation
├── tests/
│   ├── test_seed_data.py         # Verifies T0/T1/T2 schemas, split boundaries, and drift injection
│   └── test_infra_config.py      # Verifies Feast, Prometheus, Grafana provisioning & skeletons
└── docs/
    ├── STUDENT_ASSIGNMENT.md
    ├── architecture.md
    └── runbook.md
```

---

## Quickstart

### 1. Start the Local MLOps Stack
```bash
cp .env.example .env
make up          # Windows PowerShell: .\scripts\run.ps1 -Task up
make ps          # Windows PowerShell: .\scripts\run.ps1 -Task ps
```

### 2. Generate the Time-Split Datasets (`T0`, `T1`, `T2`)
- **Zero-config deterministic CorpTech generator (default):**
  ```bash
  make seed-data
  # PowerShell: .\scripts\run.ps1 -Task seed-data
  ```
- **Optional — use real Landing data from `spark-lakehouse-starter`:**
  ```bash
  docker compose exec -T spark-jupyter python scripts/seed_data.py \
    --from-landing /path/to/mounted/landing
  ```

This writes three Parquet files into `./data/`:
- `data/raw_T0_train.parquet` — Months 1–6 (`2026-01-01` – `2026-06-30`), includes `churned_within_30d`.
- `data/raw_T1_prod_normal.parquet` — Month 7 (`2026-07-01` – `2026-07-31`), unlabeled normal production batch.
- `data/raw_T2_prod_drift.parquet` — Month 8 (`2026-08-01` – `2026-08-31`), unlabeled production batch exhibiting real-world drift & upstream data issues.

### 3. Complete Milestones 1–4
1. **Milestone 1 (`feature_repo/features.py` + `src/01_build_features.py`):** Compute rolling 7d/30d PySpark features, apply Feast definitions, materialize to MinIO & Redis, and verify point-in-time joins.
2. **Milestone 2 (`notebooks/sandbox.ipynb` + `src/02_train_model.py`):** Compare Logistic Regression vs. LightGBM on a strict temporal split, log metrics/plots/signature to MLflow, and promote `@champion`.
3. **Milestone 3 (`src/03_batch_inference.py`):** Load `models:/corptech_employee_churn@champion` and score `T1` and `T2`.
4. **Milestone 4 (`src/04_drift_monitoring.py`):** Run Evidently AI against `T0` vs `T1` and `T0` vs `T2`, export HTML reports, push metrics to Prometheus Pushgateway + Postgres, and inspect the Grafana dashboard & alerts (`http://localhost:3000`).

### 4. Run Starter Tests & Lint
```bash
make test        # PowerShell: .\scripts\run.ps1 -Task test
make lint        # PowerShell: .\scripts\run.ps1 -Task lint
```

---

## CI & Security Checks

GitHub Actions ([`.github/workflows/ci.yml`](./.github/workflows/ci.yml)) runs 5 checks on pushes and pull requests to `main` and `develop`:
- `lint-and-uv`: `uv lock --check`, `uv sync --frozen --dev`, `ruff check .`, `ruff format --check .`, `bash -n infra/minio/init-buckets.sh`, `docker compose config --quiet`
- `unit-tests`: `uv run pytest -v` on Python 3.11 + Java 17
- `gitleaks`: Git history secret scan
- `semgrep`: OSS SAST across Python, Dockerfiles, Compose, and secrets
- `trivy`: `CRITICAL,HIGH` vulnerability, secret, and Dockerfile/Compose IaC scans
