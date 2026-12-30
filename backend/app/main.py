from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1 import backup as backup_api
from app.api.v1 import datasets as datasets_api
from app.api.v1 import experiments as experiments_api
from app.api.v1 import predictions as predictions_api
from app.api.v1 import registry as registry_api
from app.api.v1.router import api_router
from app.core.config import Settings, settings as default_settings
from app.core.errors import AppError
from app.ml.experiment_runner import ExperimentManager
from app.storage.local_storage import LocalStorage


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    cfg = custom_settings or default_settings
    storage = LocalStorage(cfg.data_dir)
    manager = ExperimentManager(storage, cfg)

    app = FastAPI(
        title=cfg.app_name,
        version="0.1.0",
        description="Transparent, reproducible AutoML API for tabular datasets.",
    )
    app.state.settings = cfg
    app.state.storage = storage
    app.state.manager = manager

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_origin_regex=cfg.cors_origin_regex or None,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.dependency_overrides[datasets_api.get_settings] = lambda: cfg
    app.dependency_overrides[datasets_api.get_storage] = lambda: storage
    app.dependency_overrides[experiments_api.get_storage] = lambda: storage
    app.dependency_overrides[experiments_api.get_manager] = lambda: manager
    app.dependency_overrides[predictions_api.get_storage] = lambda: storage
    app.dependency_overrides[predictions_api.get_manager] = lambda: manager
    app.dependency_overrides[predictions_api.get_settings] = lambda: cfg
    app.dependency_overrides[registry_api.get_storage] = lambda: storage
    app.dependency_overrides[registry_api.get_manager] = lambda: manager
    app.dependency_overrides[backup_api.get_storage] = lambda: storage
    app.dependency_overrides[backup_api.get_settings] = lambda: cfg

    @app.exception_handler(AppError)
    async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"error": exc.to_dict()})

    @app.exception_handler(Exception)
    async def unhandled_error_handler(_: Request, __: Exception) -> JSONResponse:
        # Never expose stack traces or raw cell values to clients.
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "An unexpected server error occurred.",
                    "hint": "Retry the request or check backend server logs.",
                }
            },
        )

    @app.get("/", tags=["system"])
    def root() -> dict[str, str]:
        return {"status": "ok", "service": cfg.app_name, "health": "/health", "docs": "/docs"}

    @app.get("/health", tags=["system"])
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "service": cfg.app_name,
            "limits": {
                "max_upload_mb": cfg.max_upload_mb,
                "max_rows": cfg.max_rows,
                "max_cols": cfg.max_cols,
                "default_budget_seconds": cfg.default_budget_seconds,
            },
            "storage_mode": cfg.storage_mode,
            "persistent": cfg.storage_mode == "local",
        }

    app.include_router(api_router, prefix=cfg.api_prefix)
    return app


app = create_app()
