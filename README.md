# DataPilot AI

**From Raw Data to Intelligent Models.** — Transparent, reproducible, leakage-safe AutoML for tabular datasets.

DataPilot AI is a local-first open-source web workbench (FastAPI + scikit-learn backend, React + TypeScript + Vite + Plotly frontend) built for both beginners and experienced data scientists.

## Features

- **Multi-dataset upload & Combine (`Combine Datasets`):** upload multiple `.csv` / `.xlsx` files simultaneously, inspect schema overlap and suggested join keys, preview **append (`concat`)** or **join (`inner`, `left`, `right`, `full`)** with unmatched-key and row-multiplication diagnostics, and track parent lineage without modifying originals.
- **Explicit dataset roles:** keep datasets independent, or assign separate external **validation** and **final test** datasets alongside your training dataset.
- **Dataset analysis workbench:** 5 tabs — **Overview**, **Data Preview**, **Data Quality**, **Statistics**, and **Correlations** (interactive Pearson heatmap + strong pairs) — plus in-memory byte usage and sortable column schema.
- **3-panel Data Preparation:** live before/after preview, global & per-column preprocessing controls, opt-in IQR outlier clipping, opt-in duplicate removal, and proposed-vs-applied explanation panel.
- **AutoML Engine (16 CPU-friendly models):** Automatic & Custom modes covering Logistic Regression, Decision Tree, Random Forest, KNN, SVM, Gradient Boosting, HistGradientBoosting, Linear Regression, Ridge, Lasso, Dummy baselines, plus honest optional detection for XGBoost/LightGBM.
- **Leakage-safe evaluation & explanations:** fresh `Pipeline` + `ColumnTransformer` fitted strictly inside CV folds; holdout test set stays untouched until single-pass final evaluation; chronological `OperationEvent` log rendered deterministically in plain English.
- **Live Prediction Studio (`Live Prediction`):**
  - **Manual mode:** custom inputs with numeric range/median hints, category autocomplete, **Load real row**, **one-click live auto-predict** (debounced), and an animated **speedometer gauge** showing model confidence (classification) or target-range position (regression).
  - **Batch mode:** upload CSV/XLSX, validate schema (`matched`/`missing`/`extra`), map renamed columns, preserve optional row IDs, download formula-neutralized `predictions.csv`, and review persisted prediction history.
- **Model Registry (`Model Registry`):** register completed experiments as immutable versions (`v1`, `v2`, …) and promote stages (`candidate`, `staging`, `production`, `archived`).
- **Interactive HTML Dashboard, Reports & Notebook Exports:** offline-safe XSS-escaped HTML training dashboard, standalone Jupyter Notebook (`.ipynb`) with exact commands and inlined helpers, fitted `.joblib` pipeline, cleaned CSV, JSON manifest, and HTML report.

## Core principles

1. No silent destructive transformations or silent dataset merges.
2. No data leakage: preprocessing fits strictly inside training folds; final test set is never used for selection.
3. No invented explanations or fabricated metrics: every explanation renders from a recorded `OperationEvent`.
4. Reproducibility: SHA-256 fingerprints, lineage, seed, package versions, and complete pipeline exports.
5. Safe handling: magic-byte validation, resource limits, Windows `RLock` atomic storage, CSV formula neutralization, HTML/JSON escaping, and trusted-source warnings on `.joblib` artifacts.

## Run locally (Windows PowerShell)

### 1. Backend (FastAPI + scikit-learn)

```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8010 --reload
```

Run backend tests:

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```

### 2. Frontend (React + TypeScript + Vite)

```powershell
cd frontend
npm install
$env:VITE_API_TARGET="http://127.0.0.1:8010"
npm run dev -- --host 127.0.0.1 --port 5174 --strictPort
```

Open `http://127.0.0.1:5174/`. (If ports `8000` / `5173` are free, you can omit `--port` and `VITE_API_TARGET`.)

### 3. Regenerate synthetic sample datasets

```powershell
.\backend\.venv\Scripts\python.exe scripts\create_sample_data.py
```

## Deploy Frontend on Vercel

1. Go to [vercel.com/new](https://vercel.com/new) and import `harshachanda-04/Data-Pilot`.
2. Set **Root Directory** to `frontend` (uses [frontend/vercel.json](frontend/vercel.json) — build command `npm run build`, output directory `dist`).
3. Host the FastAPI backend (`backend/`) on a Python host (e.g. Render, Railway, or Fly.io) with `DATAPILOT_CORS_ORIGINS` set to your Vercel URL.
4. Add environment variable **`VITE_API_BASE`** in Vercel pointing to your deployed backend URL (e.g. `https://datapilot-api.onrender.com`), then deploy.

## REST API highlights (`/api/v1`)

- `GET /health` · `GET /api/v1/models`
- `POST/GET /api/v1/datasets` · `GET/DELETE /api/v1/datasets/{id}` · `GET .../preview` · `.../correlations` · `.../lineage`
- `POST /api/v1/datasets/compatibility` · `.../combine/preview` · `.../combine` · `.../target-check` · `.../preparation-preview`
- `POST/GET /api/v1/experiments` · `GET/DELETE /api/v1/experiments/{id}` · `POST .../cancel` · `GET .../events` · `.../leaderboard` · `.../dashboard` · `.../notebook` · `.../notebook/download`
- `POST /api/v1/experiments/{id}/predict` · `.../predict/batch/inspect` · `.../predict/batch` · `GET /api/v1/predictions/history`
- `GET/POST /api/v1/registry/models` · `POST /api/v1/registry/models/{id}/versions/{v}/stage` · `DELETE .../models/{id}`
- `GET /api/v1/artifacts/{id}/download`

## Security & limitations

- Do not deserialize untrusted `.pkl` / `.joblib` files.
- Single-user local MVP (no authentication/RBAC yet); do not expose publicly with sensitive data without auth, authorization, rate limits, and isolated workers.
