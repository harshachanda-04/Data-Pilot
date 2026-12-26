# System Architecture

## 1. Architecture goals

- Keep the ML engine independent from the web interface.
- Make experiments reproducible and auditable.
- Separate user-uploaded raw data from derived artifacts.
- Support synchronous local development first and background jobs for larger hosted workloads.
- Keep the first release simple enough for a single developer.

## 2. High-level architecture

```text
Browser (React + TypeScript)
        |
        | HTTPS / JSON API
        v
FastAPI application
  |        |          |
  |        |          +--> Experiment/job manager
  |        +-------------> Dataset service
  +----------------------> Auth / project service (later)
        |
        v
Application services
  |-- profiling
  |-- preprocessing configuration
  |-- experiment orchestration
  |-- evaluation and leaderboard
  |-- explanation/event log
  |-- artifact export
        |
        v
ML engine (Pandas / NumPy / scikit-learn)
        |
        +--> Local artifact storage (MVP)
        +--> PostgreSQL metadata (later MVP+)
        +--> Redis/Celery workers (when async jobs are introduced)
```

## 3. Recommended technology choices

### MVP
- Frontend: React, TypeScript, Vite.
- Styling: Tailwind CSS with accessible component primitives.
- Backend: Python, FastAPI, Pydantic.
- Data: Pandas, NumPy, openpyxl.
- ML: scikit-learn.
- Visualization: Plotly.
- Artifact serialization: joblib for trusted local artifacts.
- Tests: pytest, HTTPX, Vitest and Playwright (later).
- Local storage: filesystem under a non-public data directory.

### Later
- PostgreSQL for users, projects and experiment metadata.
- Redis + Celery for background training jobs.
- Object storage (S3-compatible) for hosted artifacts.
- Docker Compose for reproducible deployment.
- SHAP for advanced feature explanations, subject to model and dataset compatibility.

Do not add Redis, Celery, Kubernetes or cloud services before a working local end-to-end experiment exists.

## 4. Backend module responsibilities

### Dataset service
- Validate file size, extension and content signature where applicable.
- Parse supported formats with safe options.
- Assign dataset ID and immutable original file.
- Return a bounded preview and schema.
- Compute a stable content fingerprint.

### Profiler
- Row/column counts, inferred dtypes, missingness, duplicate count, unique counts.
- Numeric summaries and categorical frequency summaries.
- Detect likely identifier columns and high-cardinality columns as warnings, not automatic deletions.

### Task inference
- Suggest classification or regression based on target dtype and cardinality.
- Require user confirmation when ambiguous.
- Never infer target solely from column position or a guessed column name.

### Preprocessing engine
Use sklearn `Pipeline` and `ColumnTransformer`.
- Numeric: median imputation; optional standardization for scale-sensitive algorithms.
- Categorical: most-frequent imputation and OneHotEncoder(handle_unknown="ignore").
- Keep transformations fitted inside each training fold.
- Outlier handling is opt-in and must be fitted only on training data.
- Preserve a mapping between original and transformed feature names where possible.

### AutoML orchestrator
- Receives validated experiment configuration.
- Builds a bounded candidate model list based on task type and dataset characteristics.
- Uses a fixed seed and declared CV strategy.
- Applies a time/model budget.
- Captures scores, fit time, warnings and failures per candidate.
- Selects the winner using the declared primary metric.
- Fits the selected full pipeline on the training data after model selection.
- Evaluates once on the untouched holdout set.

### Explanation service
- Consumes structured events emitted by services.
- Produces deterministic templates for operations and metrics.
- May use an LLM later only to rephrase event facts; the LLM must not invent parameters, counts or results.
- Keep the original event data available for audit.

### Export service
- Cleaned data export with a clear definition of what "cleaned" means.
- Complete pipeline artifact (preprocessing + estimator).
- JSON experiment manifest: dataset fingerprint, feature list, target, task, seed, CV design, metrics, model parameters and dependency versions.
- PDF/HTML report can be added after core export correctness.

## 5. API sketch

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/v1/datasets` | Upload dataset |
| GET | `/api/v1/datasets/{id}` | Dataset metadata/profile |
| GET | `/api/v1/datasets/{id}/preview` | Preview rows |
| POST | `/api/v1/datasets/{id}/profile` | Run/refresh profiling |
| POST | `/api/v1/experiments` | Create experiment |
| GET | `/api/v1/experiments/{id}` | Experiment state and summary |
| GET | `/api/v1/experiments/{id}/events` | Operation/explanation events |
| GET | `/api/v1/experiments/{id}/leaderboard` | Model comparison |
| GET | `/api/v1/experiments/{id}/artifacts` | List exports |
| GET | `/api/v1/artifacts/{id}/download` | Download generated artifact |

For local MVP, training may run in-process with strict limits. Introduce a worker queue when job duration or concurrency requires it.

## 6. Core data contracts

### DatasetProfile
- dataset_id
- filename (sanitized display name)
- content_fingerprint
- row_count, column_count
- columns[]: name, inferred_type, missing_count, missing_percent, unique_count
- duplicate_row_count
- warnings[]

### ExperimentConfig
- dataset_id
- target_column
- task_type: classification | regression
- included_features[]
- excluded_features[]
- primary_metric
- test_size
- cv_folds
- random_seed
- preprocessing_options
- candidate_models[]
- compute_budget_seconds

### OperationEvent
- event_id, experiment_id, sequence
- operation_key, status
- input_summary, parameters
- output_summary
- reason / explanation_key
- started_at, duration_ms
- warnings[]

### ModelResult
- model_key, display_name, status
- validation_metrics
- holdout_metrics (only after selection)
- fit_duration_ms
- parameters
- failure_reason (if failed)

## 7. Experiment lifecycle

```text
CREATED -> VALIDATING -> PROFILING -> READY
READY -> RUNNING -> SELECTING -> FINAL_EVALUATION -> COMPLETED
Any active state -> FAILED or CANCELLED
```

A completed experiment is immutable. A changed configuration creates a new experiment.

## 8. Security and privacy boundaries

- Store uploads outside the web root.
- Generate server-side opaque IDs; never use user filenames as paths.
- Enforce upload size, row count, column count, parse time and training time limits.
- Treat CSV formula injection when exporting for spreadsheet use.
- Do not execute uploaded code, notebooks or macros.
- Never accept user-provided pickle/joblib files for execution in the MVP.
- Use CSRF protection if cookie-based authentication is introduced.
- Add authentication, per-user authorization, rate limits and deletion controls before public multi-user hosting.
- Do not log raw cell values or sensitive data.
