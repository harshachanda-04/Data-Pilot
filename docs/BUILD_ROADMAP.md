# Build Roadmap — Step by Step

## Rule

Build one working vertical slice at a time. Do not start with the complete frontend, all algorithms or cloud deployment. The first proof is: upload a CSV, profile it, and display the result.

## Milestone 0 — Environment and repository
1. Create the repository and documentation structure.
2. Create Python virtual environment.
3. Install FastAPI, Uvicorn, Pandas, NumPy, scikit-learn, openpyxl, Pydantic and pytest.
4. Create a minimal FastAPI health endpoint.
5. Add a test for the health endpoint.

**Done when:** backend starts locally and tests pass.

## Milestone 1 — Dataset upload and profile
1. Implement upload endpoint with size and extension limits.
2. Parse CSV and XLSX safely.
3. Generate opaque dataset ID and store original file outside public folders.
4. Profile row/column count, types, missing values, duplicates and unique counts.
5. Return preview and profile JSON.
6. Build a minimal frontend upload page and profile view.

**Done when:** a user uploads a sample CSV and sees a truthful profile.

## Milestone 2 — Explicit target and task setup
1. Let user choose target column.
2. Suggest classification/regression based on target values.
3. Require confirmation or correction.
4. Let user choose primary metric and holdout size.
5. Validate target leakage warnings and unsupported cases.

**Done when:** experiment configuration is validated before training.

## Milestone 3 — Leakage-safe preprocessing
1. Separate feature columns and target.
2. Build numeric and categorical transformers.
3. Use Pipeline and ColumnTransformer.
4. Keep transformations inside cross-validation.
5. Add configurable preprocessing options.
6. Emit structured events with exact parameters and effects.

**Done when:** mixed-type data trains without leakage and event logs match actual transformations.

## Milestone 4 — Baseline AutoML
1. Implement small classification model registry.
2. Implement small regression model registry.
3. Add cross-validation and primary-metric ranking.
4. Add time and candidate limits.
5. Fit selected pipeline and evaluate once on holdout.
6. Display leaderboard and failures.

**Done when:** classification and regression sample experiments complete and compare at least three models.

## Milestone 5 — Explanations and exports
1. Render event logs in plain language.
2. Export cleaned data with clear semantics.
3. Export complete fitted pipeline.
4. Export metrics and experiment manifest.
5. Test inference from exported pipeline on raw rows.

**Done when:** a user can reproduce inference outside the website.

## Milestone 6 — UX hardening
1. Add guided and custom setup.
2. Add progress stages, cancellation and actionable errors.
3. Add responsive and keyboard-accessible layouts.
4. Add charts and experiment history.
5. Add feature importance where supported.

**Done when:** a beginner and a practitioner can each complete their intended workflow.

## Milestone 7 — Public beta readiness
1. Add authentication and per-user authorization.
2. Add background workers and concurrency/resource limits.
3. Add database and object storage.
4. Add retention/deletion controls and privacy documentation.
5. Add CI, dependency scanning, security policy and contribution guide.
6. Deploy with monitoring and backups.

**Done when:** multi-user hosted use is safe enough for a limited beta.

## First implementation session

Start with Milestone 0 only. Do not write the whole application in one go.

Suggested backend commands (run from the repository root on Windows PowerShell):

```powershell
mkdir backend
cd backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install fastapi uvicorn pandas numpy scikit-learn openpyxl pydantic pytest httpx
```

Then create `app/main.py` with a FastAPI app and `/health` endpoint. Add `tests/test_health.py`, run `pytest`, and start the server with:

```powershell
uvicorn app.main:app --reload
```

If PowerShell blocks activation, use the environment's Python executable directly:
`.\.venv\Scripts\python.exe -m pip install ...`
