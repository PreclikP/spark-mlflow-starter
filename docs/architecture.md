# MLOps Architecture Design Document

> **Instructions:** Complete each section below as you implement Milestones 1–4. Replace all `<!-- TODO: ... -->` placeholders with your concrete implementation choices, model comparison results, and Grafana evidence.

---

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    Raw["Parquet Splits (T0 / T1 / T2)"] --> Spark["PySpark Feature Engineering"]
    Spark --> MinIO[("MinIO: feast-offline")]
    MinIO --> Feast["Feast Feature Store"]
    Feast --> Redis[("Redis Online Store")]
    Feast --> Train["02_train_model.py (Temporal Split)"]
    Train --> MLflow["MLflow Tracking & Registry (@champion)"]
    MLflow --> MinIOArt[("MinIO: mlflow artifacts")]
    MLflow --> Infer["03_batch_inference.py"]
    Raw --> Infer
    Infer --> Preds["Predictions Parquet (T1 / T2)"]
    Preds --> Monitor["04_drift_monitoring.py (Evidently 0.7)"]
    Monitor --> Pushgw["Prometheus Pushgateway"]
    Pushgw --> Prom["Prometheus"]
    Monitor --> PG[("Postgres: mlops_monitoring.drift_runs")]
    Prom --> Grafana["Grafana Dashboard & Alerts"]
    PG --> Grafana
```

---


## 2. Feast Point-in-Time Join & Leakage Prevention (Milestone 1)

### Feature Engineering

The feature engineering pipeline is implemented in
`src/01_build_features.py` using PySpark Window functions.

Observations are partitioned by `emp_id` and ordered by
`event_timestamp`. Rolling windows include the current observation
and previous observations only.

| Feature | Calculation |
| :--- | :--- |
| `avg_daily_hours_7d` | Average daily hours over rowsBetween(-6, 0) |
| `avg_daily_hours_30d` | Average daily hours over rowsBetween(-29, 0) |
| `overtime_days_7d` | Number of days with daily_hours > 9.0 |
| `weekend_work_days_30d` | Sum of weekend work indicators |
| `avg_billable_ratio_30d` | Average billable ratio over 30 observations |

The windows correspond to calendar days when employee observations
are recorded daily without gaps.

### Feature Store Configuration

- **Offline Store URI:** `s3://feast-offline/features/employee_churn_features.parquet`
- **Online Store:** Redis (`redis:6379`)
- **Entity:** `emp_id`
- **Feature View:** `employee_churn_features`
- **Timestamp field:** `event_timestamp`
- **Created timestamp:** `created_timestamp`
- **Feature TTL:** 365 days
- **Registered features:** 18

The engineered feature table is stored as a single Parquet file
in MinIO. Timestamp columns are converted to UTC.
The target variable `churned_within_30d` is excluded from
the offline feature table to prevent accidental target leakage.

### Point-in-Time Join

Feast retrieves historical features using the employee identifier
and the requested event timestamp. Only observations available
at or before the requested event timestamp are eligible.

The verification compares retrieved rolling averages against
independently calculated Pandas rolling averages.

Redis stores the latest materialized feature values for each
employee.

### Validation Results

The implementation was verified using the Cloudflare R2
200-day student dataset.

| Validation metric | Result |
| :--- | :--- |
| Input observations | 211,051 |
| Output observations | 211,051 |
| Offline table columns | 24 |
| Registered Feast features | 18 |
| Historical feature retrieval | Passed |
| Point-in-time verification | Passed |
| Redis materialization | Passed |
| Online feature retrieval | Passed |
| Automated tests | 27/27 passed |
| Ruff lint and formatting | Passed |
| End-to-end `make build-features` | Passed |

Example verification for employee `EMP_0001`:

| Event timestamp (UTC) | 7-day average | 30-day average |
| :--- | ---: | ---: |
| 2026-01-01 12:00:00 | 9.750 | 9.750 |
| 2026-01-02 00:00:00 | 9.625 | 9.625 |
| 2026-06-30 00:00:00 | 5.500 | 5.517 |
| Latest Redis values | 5.500 | 5.517 |

The matching historical and online values confirm consistency
for the tested employee.

### Limitations

Row-based windows assume consecutive daily observations.
Upstream data availability and preprocessing must also be
considered when evaluating potential temporal leakage.

The current validation confirms the tested rolling-window
and point-in-time retrieval behavior, but does not independently
prove the absence of leakage in every upstream input attribute.

---


## 3. Experiment Comparison & Champion Promotion Policy (Milestone 2)

<!-- TODO: Summarize your model comparison from `notebooks/sandbox.ipynb` and your automated promotion rule in `src/02_train_model.py`. -->

| Model | Temporal Split Cutoff | Validation ROC-AUC | Validation F1 | Business Profit (EUR) | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |
| LightGBM (Challenger) | `2026-05-15` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |

- **Promotion Gate Logic:** <!-- TODO: Describe which metric decides promotion and how MlflowClient handles missing initial @champion -->

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

<!-- TODO: Document your findings when comparing T0 vs T1_normal and T0 vs T2_drift:
1. Observed PSI values, drifted feature share, and missing-value ratios for T1 vs T2.
2. Why `03_batch_inference.py` still succeeds without throwing an exception on T2, yet produces shifted predictions.
3. Recommended remediation steps (upstream DQ gate, retraining vs fixing upstream pipeline).
-->

| Batch | Dataset Drift Detected | Drifted Features Share | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |
| `T2_drift` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |

### Grafana Dashboard Screenshots

<!-- TODO: Save compressed PNG screenshots under `docs/images/` and link them below. -->
- **Healthy Batch (`T1_normal`):** `<!-- TODO: add screenshot link -->`
- **Drift & DQ Alert (`T2_drift`):** `<!-- TODO: add screenshot link -->`
