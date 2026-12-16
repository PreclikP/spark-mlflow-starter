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

## 4. Decoupled Batch Inference (Milestone 3)

### Inference Architecture

The batch inference pipeline is implemented in
`src/03_batch_inference.py`.

The script is independent of `src/02_train_model.py`
and does not contain model-specific training
hyperparameters or hardcoded model artifact paths.

The production model is loaded from the MLflow Registry:

`models:/corptech_employee_churn@champion`

The alias is resolved to a concrete registered model
version before loading the model and its signature.

Both verified production batches used model version 1.

### Feature Engineering and Historical Context

The inference pipeline reuses the PySpark rolling
feature implementation from Milestone 1.

The following historical datasets are included:

| Production batch | Historical context |
| :--- | :--- |
| T1_normal | T0 |
| T2_drift | T0 and T1_normal |

Historical observations are restricted to timestamps
preceding the current production batch.

Rolling features are calculated per employee using
the current and preceding observations only.

Only current-batch observations are exported.

All five rolling features were independently
recalculated using Pandas and compared against
the PySpark outputs.

All 207,810 rolling feature values across 41,562
production observations matched within the specified
numerical tolerance.

### Model Input Contract

Input feature names and ordering are obtained from
the registered MLflow model signature.

The verified champion requires 18 predictive features.

Numerical inputs are converted to float64 and
categorical inputs preserve missing values.

Employee identifiers, timestamps and target labels
are excluded from the predictive feature matrix.

Missing features and duplicate employee timestamps
are rejected explicitly.

### Prediction and Data Quality

The registered model contains its preprocessing
pipeline, classifier and optimized decision threshold.

The inference script uses predict and predict_proba
without retraining or redefining the threshold.

Missing eNPS values are handled by the model's
fitted numerical imputer.

Original monitored attributes, including missing
values, are preserved in the exported dataset.

This allows downstream monitoring to detect upstream
data-quality problems even when inference succeeds.

### Verified Production Results

| Metric | T1_normal | T2_drift |
| :--- | ---: | ---: |
| Input observations | 20,781 | 20,781 |
| Output observations | 20,781 | 20,781 |
| Model features | 18 | 18 |
| Output columns | 30 | 30 |
| Registered model version | 1 | 1 |
| Missing eNPS values | 0 | 3,117 |
| eNPS missing ratio | 0.00% | 15.00% |
| Mean daily hours | 5.282987 | 7.396182 |
| Mean predicted probability | 0.019818 | 0.022277 |
| Median predicted probability | 0.002031 | 0.002164 |
| Positive predictions | 774 | 902 |
| Positive prediction rate | 3.72% | 4.34% |
| Missing predictions | 0 | 0 |

The drifted batch produced 128 additional positive
predictions, an increase of approximately 16.54%.

Mean predicted probability increased by approximately
12.41% relative to the normal batch.

### Output Data Contract

The prediction files are:

- `data/predictions_T1_normal.parquet`
- `data/predictions_T2_drift.parquet`

The output preserves the original 18 input columns
and adds five engineered rolling features and seven
prediction and model metadata columns.

| Column | Description |
| :--- | :--- |
| prediction | Binary prediction, int32 |
| prediction_proba | Positive-class probability, float64 |
| batch_name | Logical production batch identifier |
| model_uri | Requested MLflow Registry URI |
| model_name | Registered model name |
| model_version | Concrete registered model version |
| resolved_model_uri | Version-specific model URI |

All predictions were binary and all probabilities
were finite and within the interval [0, 1].

Original input rows and monitored feature values
were preserved.

### Validation and Limitations

- End-to-end T1 inference: passed.
- End-to-end T2 inference: passed.
- Model signature alignment: passed.
- Independent rolling feature verification: passed.
- Original input preservation: passed.
- Missing eNPS handling: passed.
- Automated tests: 47/47 passed.
- Ruff lint and formatting: passed.

T2 is an artificially shifted and modified copy of T1.
For this implementation it is treated as a subsequent
production batch with T0 and T1 as historical context.

The rolling windows are observation-based rather than
strict calendar-day windows. Missing calendar days
are not artificially generated.

Custom batch files require explicit history inputs
when preceding observations are needed.

The loader supports the registered scikit-learn
binary classifier interface used by the M2 candidates.

Production labels are unavailable. Differences in
prediction distributions therefore do not establish
a change in actual churn or predictive accuracy.

Formal drift detection and incident diagnosis are
performed in Milestone 4.

---

## 5. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestone 4)

### Monitoring Architecture

The monitoring pipeline is implemented in
`src/04_drift_monitoring.py` using Evidently 0.7.23.

The pipeline compares production batches against a
reference dataset, generates interactive HTML reports,
publishes metrics to Prometheus Pushgateway and stores
an audit record in PostgreSQL.

Grafana consumes Prometheus metrics and PostgreSQL
run history through the provisioned data sources.

### Reference Dataset and Feature Alignment

The scored T0 reference contains 211,051 observations.
T1 and T2 each contain 20,781 observations.

All three datasets were scored using registered
LightGBM model version 1.

The pipeline monitors 16 raw input features and
separately evaluates prediction probability drift.

Identifiers, timestamps, labels and model metadata
are excluded from the drift feature matrix.

Model names and versions must match when comparing
scored reference and current datasets.

### Drift Detection Policy

| Metric | Threshold |
| :--- | :--- |
| Individual feature PSI | >= 0.10 |
| Drifted input features share | >= 0.30 |
| Prediction probability PSI | >= 0.20 |
| eNPS missing ratio | > 0.05 |

The aggregated dataset drift flag is activated when
the drifted input feature share reaches 30 percent
or prediction PSI reaches 0.20.

Prediction drift is measured separately from the
16-feature input drift share.

Missing-value monitoring is independent of PSI.

### Verified Results

| Metric | T0 vs T1 | T0 vs T2 |
| :--- | ---: | ---: |
| Monitored input features | 16 | 16 |
| Drifted input features | 2 | 3 |
| Drifted input feature share | 0.1250 | 0.1875 |
| Maximum feature PSI | 0.705122 | 4.411478 |
| Daily hours PSI | 0.004312 | 4.411478 |
| Months since promotion PSI | 0.705122 | 0.705122 |
| Tenure PSI | 0.233116 | 0.233116 |
| Prediction PSI | 0.339568 | 0.287599 |
| Missing eNPS ratio | 0.000000 | 0.149993 |
| Mean daily hours | 5.282987 | 7.396182 |
| Mean predicted probability | 0.019818 | 0.022277 |
| Dataset drift detected | Yes | Yes |
| eNPS quality alert condition | No | Yes |

### Incident 1: Prediction Drift in T1

The normal production batch exhibits stable daily
working hours and a low input-feature drift share.

The two drifted features are months_since_promotion
and tenure_years, consistent with temporal changes
in employee history.

However, prediction PSI is 0.339568, exceeding
the configured threshold of 0.20.

Consequently, the aggregated dataset drift flag is
correctly activated for T1.

This differs from the expected STABLE scenario in
the starter sanity checks.

Possible explanations include temporal population
changes, employee composition changes and differences
between in-sample and later production predictions.

These explanations are hypotheses, not established
causal findings.

The observed metrics and prescribed thresholds
were retained without modification.

### Incident 2: Covariate Shift in Daily Hours

T2 contains an artificial increase in working hours.

Mean daily hours increased from 5.282987 in T1
to 7.396182 in T2, approximately 40 percent.

The daily_hours PSI against T0 is 4.411478,
indicating a substantial distribution shift.

Recommended response:

1. Investigate upstream timesheet transformations.
2. Confirm whether the shift reflects actual behavior.
3. Validate feature distributions and rolling windows.
4. Evaluate model performance when labels become available.
5. Retrain only if the investigation justifies it.

### Incident 3: Upstream eNPS Data Quality

T2 contains 3,117 missing eNPS observations,
approximately 15 percent of the batch.

This exceeds the configured 5 percent alert threshold.

The eNPS PSI remains low because missingness is a
separate data-quality dimension.

The model can continue scoring through its fitted
median imputer, while the monitoring layer preserves
and detects the original missing values.

Recommended response:

1. Inspect upstream survey ingestion.
2. Validate joins and missing-value handling.
3. Recover missing survey data where possible.
4. Re-run inference and monitoring after correction.

### Additional T1 versus T2 Diagnostic

| Metric | T1 vs T2 |
| :--- | ---: |
| Daily hours PSI | 2.754621 |
| eNPS PSI | 0.000111 |
| Drifted input feature share | 0.0625 |
| Prediction PSI | 0.008308 |
| Dataset drift detected | No |

This comparison isolates the artificial T2 changes.

Working hours exhibit substantial covariate drift,
but prediction distributions remain relatively stable.

The aggregate dataset rule does not activate because
neither its feature-share threshold nor its prediction
PSI threshold is exceeded.

This demonstrates a limitation of aggregate alerts:
a severe shift in one important feature can remain
below the dataset-level threshold.

A feature-specific critical alert could be considered
as a future improvement.

The diagnostic comparison is not published to
Prometheus or PostgreSQL, preserving the official
T0-based monitoring results.

### Prometheus and PostgreSQL Integration

The pipeline publishes six metric families:

- mlops_data_drift_psi
- mlops_dataset_drift_share
- mlops_dataset_drift_detected
- mlops_prediction_drift_score
- mlops_missing_value_ratio
- mlops_mean_predicted_churn_prob

Metrics are grouped by batch under the
corptech_churn_drift Pushgateway job.

PostgreSQL stores one audit row per monitoring run
in the drift_runs table of mlops_monitoring.

Both production batches successfully published
metrics and inserted audit records.

### Grafana Alerting

The provisioned alert rules evaluate:

- Dataset Drift Detected: aggregated drift flag > 0.
- Upstream eNPS Missing Values Spike: missing ratio > 5%.

The rules use the maximum across retained batch
metrics, rather than only the newest batch.

Historical batch metrics may therefore keep an
alert active until the affected metrics are replaced
or removed.

Prometheus queries confirmed both batch drift flags
and the 15 percent T2 eNPS missing ratio.

Grafana health checks confirmed database connectivity.

Both provisioned Grafana alert rules were observed in the FIRING state.
Visual evidence is available in the runbook and docs/images.

### Validation and Limitations

- Both end-to-end monitoring runs passed.
- Both HTML reports were generated.
- Prometheus Pushgateway publication passed.
- Prometheus scraping and queries passed.
- PostgreSQL persistence passed.
- Additional diagnostic comparison passed.
- Automated tests: 64/64 passed.
- Ruff lint and formatting passed.

The full T0 reference includes training observations
and is not an independent holdout dataset.

Production labels are unavailable, so monitoring
cannot establish changes in ROC AUC, F1, business
profit or actual employee churn.

If an unscored reference is supplied, prediction
drift is not measured. The exported zero score
must not be interpreted as evidence of stability.

Monitoring writes to Pushgateway and PostgreSQL
are separate operations and are not transactional
across the two services.

---
