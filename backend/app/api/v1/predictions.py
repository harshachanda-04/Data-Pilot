from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import FileResponse

from app.core.config import Settings
from app.core.errors import AppError
from app.ml.experiment_runner import ExperimentManager
from app.services.prediction_service import inspect_batch_schema, run_batch_prediction
from app.storage.local_storage import LocalStorage

router = APIRouter(tags=["predictions"])


def get_manager() -> ExperimentManager:
    raise NotImplementedError


def get_storage() -> LocalStorage:
    raise NotImplementedError


def get_settings() -> Settings:
    raise NotImplementedError


@router.post("/experiments/{experiment_id}/predict/batch/inspect")
async def inspect_batch_file(
    experiment_id: str,
    file: UploadFile = File(...),
    manager: ExperimentManager = Depends(get_manager),
    settings: Settings = Depends(get_settings),
) -> dict[str, object]:
    exp = manager.get_experiment(experiment_id)
    content = await file.read(settings.max_upload_bytes + 1)
    return inspect_batch_schema(
        exp=exp,
        filename=file.filename or "batch.csv",
        content=content,
        settings=settings,
    )


@router.post("/experiments/{experiment_id}/predict/batch")
async def predict_batch_file(
    experiment_id: str,
    file: UploadFile = File(...),
    column_mapping: str = Form(default="{}"),
    id_column: str | None = Form(default=None),
    manager: ExperimentManager = Depends(get_manager),
    storage: LocalStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> dict[str, object]:
    try:
        mapping = json.loads(column_mapping) if column_mapping else {}
        if not isinstance(mapping, dict):
            raise ValueError("must be an object")
    except ValueError as exc:
        raise AppError("invalid_mapping", "column_mapping must be a valid JSON object.", status_code=400) from exc

    exp = manager.get_experiment(experiment_id)
    content = await file.read(settings.max_upload_bytes + 1)
    return run_batch_prediction(
        exp=exp,
        filename=file.filename or "batch.csv",
        content=content,
        column_mapping={str(k): str(v) for k, v in mapping.items() if v},
        id_column=id_column or None,
        storage=storage,
        settings=settings,
    )


@router.get("/predictions/history")
def get_prediction_history(storage: LocalStorage = Depends(get_storage)) -> list[dict[str, object]]:
    return storage.load_prediction_history()


@router.get("/predictions/jobs/{job_id}/download")
def download_batch_prediction(
    job_id: str,
    storage: LocalStorage = Depends(get_storage),
) -> FileResponse:
    meta = storage.load_batch_prediction_meta(job_id)
    path = Path(meta["path"]).resolve()
    try:
        path.relative_to(storage.root.resolve())
    except ValueError as exc:
        raise AppError("path_error", "Invalid prediction job path.", status_code=400) from exc
    if not path.exists():
        raise AppError("file_not_found", "Prediction output CSV is missing.", status_code=404)
    return FileResponse(path=path, media_type="text/csv", filename=meta["filename"])
