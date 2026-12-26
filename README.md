# DataPilot AI

**Transparent, reproducible AutoML for tabular datasets.**

DataPilot AI is a local-first open-source web workbench for beginners and data practitioners. Upload a CSV or XLSX dataset, inspect and profile it, configure leakage-safe preprocessing, train and compare baseline models, read plain-language explanations generated strictly from recorded execution events, and export reproducible artifacts.

## Core principles

1. No silent destructive transformations.
2. No data leakage: all learned preprocessing is fitted strictly inside training folds.
3. No invented explanations: every explanation renders from a structured `OperationEvent`.
4. Reproducibility: records dataset fingerprint, configuration, random seed, package versions and metrics.
5. Safe file handling: validates content and limits, stores uploads outside public directories, neutralizes CSV formulas, and never loads untrusted pickle files.
6. Honest evaluation: keeps holdout scores separate from cross-validation scores and states limitations beside every metric.

## Quick start

### Option A — Streamlit App (and Streamlit Community Cloud)

```powershell
.\backend\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Deploy on [Streamlit Community Cloud](https://share.streamlit.io): select this repository, branch `main`, and main file path `streamlit_app.py` (uses root [requirements.txt](requirements.txt) and [.streamlit/config.toml](.streamlit/config.toml)).

### Option B — Full Web Workbench (FastAPI + React/Vite)

### 1. Backend (FastAPI + scikit-learn)

```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

Run backend tests:

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest
```

### 2. Frontend (React + TypeScript + Vite + Tailwind + Plotly)

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 in your browser. The Vite dev server proxies `/api` and `/health` to `http://127.0.0.1:8000`.

### 3. Sample datasets

Regenerate deterministic synthetic sample CSVs:

```powershell
.\backend\.venv\Scripts\python.exe scripts\create_sample_data.py
```

## Documentation

- [Product requirements](docs/PRODUCT_REQUIREMENTS.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Design system and UX](docs/DESIGN.md)
- [Repository structure](docs/STRUCTURE.md)
- [Validation and testing](docs/VALIDATION.md)
- [Build roadmap](docs/BUILD_ROADMAP.md)

## MVP non-goals

- Deep learning and GPU training.
- Time-series, NLP, computer vision and unsupervised AutoML.
- Distributed training and multi-node orchestration.
- Public sharing of uploaded datasets or hosted multi-user auth.
- Guaranteeing a specific accuracy or production suitability.
