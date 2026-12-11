# Course Project Assignment: Production MLOps Stack for Employee Churn Prediction

## 1. Scenario & Objective

Following your work on the **CorpTech Consulting** Medallion Lakehouse (`spark-lakehouse-starter`), the People Analytics & Engineering leadership wants to put the **30-day Employee Churn** predictive model into production—complete with a reproducible Feature Store, experiment tracking, decoupled batch inference, and automated drift observability.

Rather than running one-off notebooks, you will build a 4-stage production MLOps pipeline backed by **PySpark**, **Feast (MinIO + Redis)**, **MLflow + PostgreSQL**, **Evidently AI**, **Prometheus Pushgateway**, and **Grafana**.

---

## 2. Dataset & Production Time-Splits

You work on the **exact same 200-day CorpTech dataset** hosted in Cloudflare R2 (`R2_PREFIX=course-2026`) as `spark-lakehouse-starter`:

1. Copy `.env.example` to `.env` and fill in your instructor-provided `R2_ACCOUNT_ID`, `R2_BUCKET_NAME`, `R2_PREFIX=course-2026`, `R2_STUDENT_ACCESS_KEY_ID`, and `R2_STUDENT_SECRET_ACCESS_KEY` (or optional `DATASET_DOWNLOAD_URL`).
2. Download and SHA-256-verify the landing payload into `./data/landing`:
   - **macOS / Linux / Git Bash:** `./scripts/download_data.sh` *(or `make download-data`)*
   - **Windows PowerShell:** `.\scripts\download_data.ps1` *(or `.\scripts\run.ps1 -Task download-data`)*
   - **Verify without re-downloading:** `./scripts/download_data.sh --verify-only`
3. Build the chronological Parquet batches via `make seed-data` (or `.\scripts\run.ps1 -Task seed-data`; automatically triggers R2 download if `./data/landing` is empty and `.env` contains `R2_*`):

| File | Date Window | Label Included? | Role in Lifecycle |
| :--- | :--- | :---: | :--- |
| `data/raw_T0_train.parquet` | `2026-01-01` – `2026-06-30` (Months 1–6) | Yes (`churned_within_30d`) | Offline feature build, temporal train/val split, reference distribution |
| `data/raw_T1_prod_normal.parquet` | `2026-07-01` – `2026-07-31` *(or `07-19` on 200-day R2 slice)* | No | Healthy production scoring batch (stable distribution) |
| `data/raw_T2_prod_drift.parquet` | `2026-08-01` – `2026-08-31` *(or shifted `+31d` from `T1`)* | No | Degraded production batch simulating real-world shift & upstream breakage |

*(Alternative options: pass `--from-landing <path>` if `./data/landing` lives elsewhere, or run `make seed-data-synthetic` / `.\scripts\run.ps1 -Task seed-data-synthetic` for an offline synthetic demo when R2 credentials are unavailable.)*

### Input Schema

- **Entity & Timestamp:** `emp_id` (`string`), `event_timestamp` (`timestamp[us, tz=UTC]`)
- **HR Profile:** `department`, `seniority_level`, `work_mode`, `hourly_rate_eur`, `compa_ratio`, `tenure_years`, `months_since_promotion`, `distance_km`
- **Timesheet Activity:** `daily_hours`, `is_weekend_work`, `billable_ratio`
- **Pulse Survey Drivers:** `enps_score` (`0–10`), `work_life_balance`, `compensation_fairness`, `manager_support`, `career_growth` (`1–5`)
- **Target (`T0` only):** `churned_within_30d` (`0` / `1`)

---

## 3. Milestones

### Milestone 1: Feature Engineering & Feature Store (`feature_repo/features.py`, `src/01_build_features.py`)

1. Read `data/raw_T0_train.parquet` in PySpark and compute **leak-free rolling behavioral features** per `emp_id` ordered by `event_timestamp` using PySpark `Window` functions (e.g., `rowsBetween(-6, 0)` and `rowsBetween(-29, 0)`):
   - `avg_daily_hours_7d`, `avg_daily_hours_30d`
   - `overtime_days_7d` (count of days with `daily_hours > 9.0`)
   - `weekend_work_days_30d`
   - `avg_billable_ratio_30d`
   - `created_timestamp`
2. Write the engineered offline Parquet table to MinIO (`s3://feast-offline/features/employee_churn_features.parquet`).
3. Define the `emp_id` `Entity`, `FileSource` (`s3_endpoint_override=S3_ENDPOINT_URL`), and `FeatureView` in `feature_repo/features.py`, then run `feast -c feature_repo apply` and materialize into Redis (`store.materialize(...)`).
4. **Verification:** Demonstrate that `store.get_historical_features(...)` retrieves point-in-time-correct rows without future leakage, and `store.get_online_features(...)` returns low-latency values from Redis.

### Milestone 2: Experiment Tracking & Model Registry (`notebooks/sandbox.ipynb`, `src/02_train_model.py`)

1. Explore at least **two distinct model families** in `notebooks/sandbox.ipynb` (for example, a **Logistic Regression** baseline vs. **LightGBM**) using a **strict chronological train/validation split** (`--cutoff-date 2026-05-15`)—never random `train_test_split`.
2. Productionize the training pipeline in `src/02_train_model.py` pulling training features via `FeatureStore.get_historical_features(...)`.
3. Log to **MLflow** (`http://localhost:5000`):
   - Hyperparameters & feature list
   - Validation `roc_auc`, `f1`, and **Business Profit (EUR)**:
     $$\text{Business Profit (EUR)} = (\text{TP} \times 13{,}000) - (\text{FP} \times 2{,}000)$$
     *(Assumes retaining an at-risk employee avoids €15,000 replacement cost minus a €2,000 retention intervention applied to every flagged employee.)*
   - Feature importance plot artifact (`.png`)
   - Input/output schema via `mlflow.models.infer_signature(...)`
4. **Automated Champion Gate:** Compare the new run against the existing `models:/corptech_employee_churn@champion` (if present). Register and assign/move the `@champion` alias via `MlflowClient().set_registered_model_alias(...)` **only if the challenger outperforms the current champion**.

### Milestone 3: Decoupled Batch Inference (`src/03_batch_inference.py`)

1. Write a standalone inference script that knows nothing about training code, model hyperparameters, or artifact file paths.
2. Load the active production model strictly by Registry URI: `models:/corptech_employee_churn@champion`.
3. Compute the matching rolling features on the incoming batch and output scored Parquet files containing entity keys, monitored input features, `prediction` (`0`/`1`), and `prediction_proba` (`float`):
   - `data/predictions_T1_normal.parquet` (from `raw_T1_prod_normal.parquet`)
   - `data/predictions_T2_drift.parquet` (from `raw_T2_prod_drift.parquet`)

### Milestone 4: Observability & Drift Detection (`src/04_drift_monitoring.py`, Grafana)

In production, 30-day churn ground truth is not available immediately—so you must detect silent degradation early using input & prediction distributions.

1. Compare reference `T0` against `T1_normal` and `T2_drift` using **Evidently AI (`0.7.x`)**:
   ```python
   from evidently import Report
   from evidently.metrics import MissingValueCount, ValueDrift
   from evidently.presets import DataDriftPreset

   report = Report(
       [
           DataDriftPreset(method="psi"),
           ValueDrift(column="prediction_proba", method="psi"),
           MissingValueCount(column="enps_score"),
       ],
       include_tests=True,
   )
   snapshot = report.run(reference_data=ref_df, current_data=curr_df)
   snapshot.save_html(str(html_report_path))
   result = snapshot.dict()
   ```
2. Publish the computed metrics to **Prometheus Pushgateway** (`job="corptech_churn_drift"`, `grouping_key={"batch": batch_name}`) using the exact metric names configured in Grafana (`src/common/config.py`):

| Metric Name | Labels | Meaning |
| :--- | :--- | :--- |
| `mlops_dataset_drift_detected` | `batch` | `1.0` when dataset drift or prediction drift exceeds threshold, else `0.0` |
| `mlops_dataset_drift_share` | `batch` | Share of monitored columns with detected drift (`0.0`–`1.0`) |
| `mlops_prediction_drift_score` | `batch` | PSI score on `prediction_proba` |
| `mlops_data_drift_psi` | `batch`, `feature` | Per-feature PSI score |
| `mlops_missing_value_ratio` | `batch`, `feature` | Missing-value share (`0.0`–`1.0`, e.g. `feature="enps_score"`) |
| `mlops_mean_predicted_churn_prob` | `batch` | Mean predicted churn probability for the batch |

3. Insert a run summary row into Postgres `mlops_monitoring.drift_runs`:
   `batch_name`, `model_name`, `model_version`, `dataset_drift_detected`, `drifted_features_share`, `max_feature_psi`, `prediction_drift_score`, `enps_missing_ratio`, `daily_hours_mean`, `mean_predicted_prob`, `report_path`.
4. **Diagnosis & Deliverable:** Inspect Grafana (`http://localhost:3000`, dashboard **CorpTech Churn MLOps — Drift & Data Quality Monitor**). Save screenshots proving:
   - `T1_normal` shows **STABLE** status with low PSI and zero alert firing.
   - `T2_drift` triggers visual **DRIFT ALERT** and **Upstream eNPS Missing Values Spike** alerts, and explain the root causes you diagnosed in `docs/architecture.md`.

---

## 4. Deliverables & Evaluation Rubric (100 Points)

| Category | Weight | Key Criteria |
| :--- | :---: | :--- |
| **Feature Engineering & Feast (Milestone 1)** | **25 pts** | Leak-free PySpark Window rolling features, MinIO offline + Redis online materialization, verified `get_historical_features()`. |
| **Experiment Tracking & Registry (Milestone 2)** | **25 pts** | Temporal split, 2+ model comparison in `sandbox.ipynb`, MLflow signature & plots, automated `@champion` promotion gate with Business Profit metric. |
| **Decoupled Batch Inference (Milestone 3)** | **20 pts** | Clean `models:/...@champion` loading, consistent feature alignment, `T1` and `T2` scored outputs with probabilities. |
| **Drift Monitoring & Observability (Milestone 4)** | **20 pts** | Evidently 0.7 PSI + missing-value analysis, Pushgateway + Postgres logging, Grafana screenshots & root-cause diagnosis of `T1` vs `T2`. |
| **Code Quality, Tests & Docs** | **10 pts** | Clean modular Python, Ruff & Pytest passing in CI, completed `docs/architecture.md` & `docs/runbook.md`. |
