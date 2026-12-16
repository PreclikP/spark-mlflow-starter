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

### Historical Training Dataset

The training pipeline is implemented in
`src/02_train_model.py`. It retrieves historical
point-in-time features from Feast using the labeled
entity spine from `data/raw_T0_train.parquet`.

Historical retrieval is performed in batches of
50 employees to limit intermediate memory consumption.

| Dataset | Observations | Positive labels | Churn rate |
| :--- | ---: | ---: | ---: |
| T0 total | 211,051 | 3,262 | 1.55% |
| Training | 158,434 | 2,246 | 1.42% |
| Validation | 52,617 | 1,016 | 1.93% |

All 18 registered features were retrieved successfully.
No missing feature values were observed in T0.

The chronological cutoff is 2026-05-15.
Training observations precede the cutoff, while
validation observations occur on or after it.

Employee identifiers, timestamps and target labels
are excluded from the predictive feature matrix.

### Preprocessing and Candidate Models

Both candidates use a scikit-learn preprocessing pipeline:

- Median imputation for numerical features.
- Standard scaling for numerical features.
- Most-frequent imputation for categorical features.
- One-hot encoding with unknown categories ignored.
- Balanced class weights to address class imbalance.

Logistic Regression is used as the baseline.
LightGBM is the challenger, configured with 200
estimators, a learning rate of 0.05 and 31 leaves.

The random seed is 42.

Decision thresholds are selected by maximizing
business profit on an internal chronological
calibration subset of the training data.

The selected threshold is persisted inside the model
using scikit-learn's FixedThresholdClassifier.

### Experiment Results

| Model | Cutoff | Validation ROC AUC | Validation F1 | Business Profit (EUR) | Champion |
| :--- | :---: | ---: | ---: | ---: | :---: |
| Logistic Regression | 2026-05-15 | 0.858398 | 0.148208 | 941,000 | No |
| LightGBM | 2026-05-15 | 0.809117 | 0.257752 | 1,825,000 | Yes |

| Model | Threshold | TP | FP | FN | TN |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.97 | 91 | 121 | 925 | 51,480 |
| LightGBM | 0.13 | 399 | 1,681 | 617 | 49,920 |

The simulated business profit is calculated as:

Business Profit = TP x EUR 13,000 - FP x EUR 2,000.

Although Logistic Regression achieves a higher ROC AUC,
LightGBM delivers EUR 884,000 more simulated profit
and detects more positive churn observations.

LightGBM is therefore selected as the production model.

Repeated training runs and the executed experiment
notebook produced identical validation metrics.

### MLflow Tracking

The production experiment is:

`corptech-employee-churn`

The notebook uses a separate experiment:

`corptech-employee-churn-sandbox`

Both candidates log:

- Model family and hyperparameters.
- Training and validation dataset sizes.
- Feature names and temporal cutoff.
- Selected decision threshold.
- ROC AUC, F1 and business profit.
- Confusion matrix components.
- Feature importance PNG artifact.
- Model input/output signature and input example.
- Serialized preprocessing and classification model.

Logistic Regression feature importance is derived
from absolute model coefficients. LightGBM uses
tree-based feature importance.

### Champion Promotion Policy

The primary selection metric is validation business
profit. ROC AUC breaks ties between new candidates.

If no champion exists, the best candidate is
registered and assigned the champion alias.

Otherwise, the existing champion is loaded and
evaluated on the same validation dataset.

A candidate replaces the champion only if its
business profit is strictly higher. Equal or worse
candidates do not change the production alias.

The selected model is registered as:

- Model name: `corptech_employee_churn`
- Registered version: 1 in the verified local registry
- Model family: LightGBM
- Alias: `champion`
- Production URI: `models:/corptech_employee_churn@champion`

The production alias and model deserialization were
verified successfully.

The repeated end-to-end training run retained the
existing champion because the new candidate achieved
the same business profit.

Initial automatic registration was also verified
using an isolated temporary registered model.

### Validation and Limitations

- End-to-end training pipeline: passed.
- Historical Feast retrieval: passed.
- Experiment notebook execution: passed.
- Champion registration and loading: passed.
- Automated champion retention: passed.
- Isolated initial automatic promotion: passed.
- Automated test suite: 36/36 passed.
- Ruff lint and formatting: passed.

Business profit is calculated per observation and
represents a simulated economic utility, not realized
company revenue. Repeated observations of the same
employee may overstate the actual economic benefit.

The prescribed timestamp cutoff does not independently
guarantee that all 30-day target labels were observable
at training time. Production deployment should verify
label maturity and consider a purged temporal split.

The validation dataset is used for model selection;
an additional untouched temporal test dataset would
be required for an independent generalization estimate.

Class-weighted model probabilities should not be
assumed to be calibrated probabilities of actual churn.

Cloudpickle model artifacts must only be loaded
from trusted sources.

The notebook imports the reusable training functions
without modifying the production champion alias.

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
