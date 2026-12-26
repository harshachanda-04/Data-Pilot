# Repository Structure

The following is the target structure. Create only the folders needed for the current milestone; do not build empty abstractions prematurely.

```text
datapilot-ai/
├── README.md
├── LICENSE
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
├── .gitignore
├── .env.example
├── docker-compose.yml                 # add when containerizing
├── docs/
│   ├── PRODUCT_REQUIREMENTS.md
│   ├── ARCHITECTURE.md
│   ├── DESIGN.md
│   ├── STRUCTURE.md
│   ├── VALIDATION.md
│   └── BUILD_ROADMAP.md
├── backend/
│   ├── pyproject.toml
│   ├── app/
│   │   ├── main.py
│   │   ├── api/
│   │   │   └── v1/
│   │   │       ├── router.py
│   │   │       └── datasets.py
│   │   ├── core/
│   │   │   ├── config.py
│   │   │   └── errors.py
│   │   ├── schemas/
│   │   │   ├── dataset.py
│   │   │   └── experiment.py
│   │   ├── services/
│   │   │   ├── upload_service.py
│   │   │   └── profiling_service.py
│   │   ├── ml/
│   │   │   ├── task_detection.py
│   │   │   ├── preprocessing.py
│   │   │   ├── experiment_runner.py
│   │   │   ├── evaluation.py
│   │   │   └── model_registry.py
│   │   ├── explanations/
│   │   │   ├── events.py
│   │   │   └── templates.py
│   │   └── storage/
│   │       └── local_storage.py
│   └── tests/
│       ├── unit/
│       ├── integration/
│       └── fixtures/
├── frontend/
│   ├── package.json
│   ├── src/
│   │   ├── app/
│   │   ├── components/
│   │   ├── features/
│   │   │   ├── upload/
│   │   │   ├── datasets/
│   │   │   ├── preparation/
│   │   │   ├── experiments/
│   │   │   ├── explanations/
│   │   │   └── exports/
│   │   ├── lib/
│   │   ├── styles/
│   │   └── types/
│   └── tests/
├── sample_data/
│   ├── classification_sample.csv
│   └── regression_sample.csv
└── scripts/
    └── create_sample_data.py
```

## Module boundaries

- `api`: HTTP parsing, validation and response mapping only.
- `services`: application use cases and orchestration.
- `ml`: deterministic data science logic; no FastAPI imports.
- `schemas`: validated request/response contracts.
- `explanations`: structured event definitions and deterministic rendering.
- `storage`: filesystem/object-storage abstraction; no business logic.
- `frontend/features`: user-facing feature areas, not generic dumping grounds.

## Naming and coding conventions

- Python: snake_case modules/functions, PascalCase classes, type hints.
- TypeScript: PascalCase components/types, camelCase functions/variables.
- API paths versioned under `/api/v1`.
- IDs are opaque and generated server-side.
- Keep raw uploads immutable; derived data is stored separately.
- Add a dependency only when a concrete requirement needs it.
