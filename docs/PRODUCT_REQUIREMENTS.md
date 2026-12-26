# Product Requirements Document (PRD)

**Product:** DataPilot AI  
**Status:** Initial product specification  
**Version:** 0.1  
**Audience:** Beginners and professional data scientists / ML practitioners

## 1. Problem statement

Preparing tabular data and running a reliable machine-learning experiment requires many separate tools and decisions. Beginners struggle to understand the workflow; experienced practitioners spend time on repetitive setup, baseline training and reporting.

DataPilot AI should streamline that workflow while keeping decisions visible, configurable and reproducible.

## 2. Product vision

A user can bring a tabular dataset into one workspace, inspect it, clean and transform it, train suitable models, compare them fairly, understand the recorded operations, and export the data and complete prediction pipeline.

## 3. Personas

### Persona A — Learner
- Understands basic spreadsheets but is still learning ML.
- Needs guided defaults, plain-language explanations and safe previews.
- Must be able to inspect and undo/adjust proposed transformations.

### Persona B — Practitioner
- Knows Python and ML evaluation.
- Needs control over target, features, validation, metrics, algorithms and preprocessing.
- Needs reproducible artifacts and detailed experiment metadata.

## 4. Product modes

### Guided automatic mode
1. Upload a supported dataset.
2. Review dataset profile and select the target column.
3. Confirm inferred task type (classification or regression).
4. Choose a primary metric or accept a clearly explained recommendation.
5. Start the experiment.
6. Review cleaning proposals, model leaderboard, explanations and exports.

Automatic means the platform proposes and executes a documented workflow after the user confirms key decisions. It does not mean silently guessing the target or deleting data.

### Custom mode
The user controls:
- Target column and included/excluded features.
- Task type, where inference is ambiguous.
- Missing-value strategy by column/type.
- Categorical encoding and numeric scaling.
- Outlier handling (off by default unless explicitly enabled).
- Validation strategy, folds and random seed.
- Candidate algorithms and search budget.
- Primary metric and optional threshold / business constraints.

## 5. MVP scope

### In scope
- Upload CSV and XLSX.
- File size and row/column limits configurable by deployment.
- Dataset preview, schema, dtypes, descriptive statistics, missingness, duplicates and cardinality.
- Target selection and classification/regression task detection with user confirmation.
- Train/test split and cross-validation.
- Leakage-safe preprocessing using scikit-learn Pipelines and ColumnTransformer.
- Classification and regression baselines.
- Model leaderboard with primary and secondary metrics, training time and validation method.
- Operation timeline / explanation panel sourced from structured events.
- Download cleaned dataset and a complete fitted pipeline artifact.
- Download metrics/configuration JSON and experiment report.
- Re-run experiment using saved configuration.

### Not in MVP
- Images, audio, text/NLP, time series and geospatial data.
- Unsupervised clustering AutoML.
- Deep learning, GPU scheduling and distributed compute.
- Multi-user teams, billing, marketplace or hosted public dataset gallery.
- Automatic deployment of user models to production.
- Guarantee of "best" model or future performance.

## 6. Functional requirements

| ID | Requirement | Priority |
|---|---|---|
| FR-01 | Upload CSV/XLSX with clear validation errors | P0 |
| FR-02 | Preview rows and infer column types | P0 |
| FR-03 | Profile missingness, duplicates, cardinality and summary statistics | P0 |
| FR-04 | Require explicit target confirmation | P0 |
| FR-05 | Detect classification vs regression and allow correction | P0 |
| FR-06 | Provide guided and custom preprocessing modes | P0 |
| FR-07 | Prevent preprocessing leakage by fitting transforms inside CV folds | P0 |
| FR-08 | Train a bounded set of baseline models | P0 |
| FR-09 | Compare models using appropriate metrics | P0 |
| FR-10 | Record every operation and parameter in structured events | P0 |
| FR-11 | Explain operations from those events | P0 |
| FR-12 | Export fitted preprocessing + estimator as one pipeline | P0 |
| FR-13 | Export cleaned dataset and experiment metadata | P0 |
| FR-14 | Support reproducible experiment configuration and random seed | P1 |
| FR-15 | Feature importance / SHAP-style explanations | P1 |
| FR-16 | Experiment history and user accounts | P2 |

## 7. Non-functional requirements

- **Correctness:** metrics must match independently reproducible calculations.
- **Security:** validate file content, not only extension; isolate user jobs; prevent path traversal; do not deserialize arbitrary uploaded pickle/joblib files.
- **Privacy:** document retention and deletion; do not use uploaded data for model training or analytics without explicit consent.
- **Performance:** MVP should handle modest tabular files within configured limits on CPU-only hardware.
- **Reliability:** long-running jobs must expose status and useful failure messages.
- **Accessibility:** keyboard navigation, semantic labels, sufficient contrast and responsive layout.
- **Internationalization:** keep UI strings externalized; initial UI language English.
- **Observability:** structured logs, job IDs, timing and sanitized error reporting.

## 8. Model selection policy

"Best model" means best observed candidate under a declared validation procedure and primary metric, not universally best or guaranteed to generalize.

- Classification metrics: accuracy, balanced accuracy, precision, recall, F1, ROC-AUC where valid, PR-AUC for suitable imbalanced tasks, confusion matrix.
- Regression metrics: MAE, RMSE, R² and optionally MAPE only when mathematically appropriate.
- Use stratified folds for classification where feasible; ordinary K-fold for regression.
- Keep a final holdout test set untouched until model selection is complete.
- Do not select on the holdout test score.
- Show class imbalance and baseline performance.
- If a metric cannot be calculated (e.g. ROC-AUC in a fold missing a class), report it as unavailable with a reason.

## 9. User journeys

### Guided journey
Upload → Profile → Select target → Confirm task/metric → Review proposed preparation → Train → Compare → Explain → Export.

### Custom journey
Upload → Profile → Configure features and transformations → Configure validation and algorithms → Train → Compare → Inspect event log → Export.

## 10. Success measures

MVP measures:
- A new user can complete a valid experiment without writing code.
- Every transformation shown in the explanation panel corresponds to an actual execution event.
- Exported pipeline accepts raw input rows with the original feature schema.
- A repeated run with the same data/configuration/seed produces equivalent results within expected library tolerances.
- No train/test leakage in automated tests.
- Upload validation rejects unsupported or oversized files safely.

## 11. Risks and mitigations

- **Misleading accuracy:** require metric selection and show validation design.
- **Data leakage:** all learned preprocessing belongs inside cross-validation pipelines.
- **Bad automatic cleaning:** preview changes; avoid deleting outliers by default; preserve original upload.
- **Resource exhaustion:** row/column/file limits, timeouts, concurrency caps and algorithm budgets.
- **Unsafe model artifacts:** warn that pickle/joblib are trusted-source-only; provide metadata and optional safer formats in a later phase.
- **Sensitive datasets:** local-first development, encryption in transit/at rest in hosted deployment, retention controls and deletion.
