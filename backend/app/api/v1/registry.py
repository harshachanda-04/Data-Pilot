from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.core.errors import AppError
from app.ml.experiment_runner import ExperimentManager
from app.storage.local_storage import LocalStorage, generate_id

router = APIRouter(prefix="/registry", tags=["registry"])

ModelStage = Literal["candidate", "staging", "production", "archived"]


def get_manager() -> ExperimentManager:
    raise NotImplementedError


def get_storage() -> LocalStorage:
    raise NotImplementedError


class RegisterModelRequest(BaseModel):
    name: str
    experiment_id: str
    notes: str = ""


class UpdateStageRequest(BaseModel):
    stage: ModelStage


@router.get("/models")
def list_registered_models(storage: LocalStorage = Depends(get_storage)) -> list[dict[str, object]]:
    return storage.load_registry()


@router.post("/models", status_code=201)
def register_model_version(
    payload: RegisterModelRequest,
    manager: ExperimentManager = Depends(get_manager),
    storage: LocalStorage = Depends(get_storage),
) -> dict[str, object]:
    name = payload.name.strip()
    if not name:
        raise AppError("invalid_name", "Model name is required.", status_code=400)
    exp = manager.get_experiment(payload.experiment_id)
    if exp.status != "COMPLETED":
        raise AppError("experiment_not_ready", "Only completed experiments can be registered.", status_code=400)

    winner = next((m for m in exp.models if m.selected), None)
    cv_val = winner.validation_metrics[exp.primary_metric].value if winner and exp.primary_metric in winner.validation_metrics else None
    hd_val = winner.holdout_metrics[exp.primary_metric].value if winner and exp.primary_metric in winner.holdout_metrics else None
    pipe_art = next((a for a in exp.artifacts if a.kind == "pipeline"), None)

    families = storage.load_registry()
    family = next((f for f in families if f["name"].lower() == name.lower()), None)
    if family is None:
        family = {
            "model_id": generate_id(),
            "name": name,
            "task_type": exp.config.task_type,
            "target_column": exp.config.target_column,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "versions": [],
        }
        families.insert(0, family)

    ver_num = len(family["versions"]) + 1
    version_entry = {
        "version": ver_num,
        "experiment_id": exp.experiment_id,
        "algorithm": exp.selected_model_name,
        "primary_metric": exp.primary_metric,
        "cv_score": cv_val,
        "holdout_score": hd_val,
        "dataset_filename": exp.dataset_filename,
        "dataset_fingerprint": exp.dataset_fingerprint,
        "stage": "candidate",
        "notes": payload.notes.strip(),
        "pipeline_artifact_id": pipe_art.artifact_id if pipe_art else None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    family["versions"].insert(0, version_entry)
    storage.save_registry(families)
    return family


@router.post("/models/{model_id}/versions/{version}/stage")
def update_model_stage(
    model_id: str,
    version: int,
    payload: UpdateStageRequest,
    storage: LocalStorage = Depends(get_storage),
) -> dict[str, object]:
    families = storage.load_registry()
    family = next((f for f in families if f["model_id"] == model_id), None)
    if family is None:
        raise AppError("model_not_found", "Registered model not found.", status_code=404)
    target = next((v for v in family["versions"] if v["version"] == version), None)
    if target is None:
        raise AppError("version_not_found", f"Version v{version} not found.", status_code=404)
    if payload.stage == "production":
        for v in family["versions"]:
            if v["stage"] == "production":
                v["stage"] = "archived"
    target["stage"] = payload.stage
    storage.save_registry(families)
    return family


@router.delete("/models/{model_id}")
def delete_registered_model(
    model_id: str,
    storage: LocalStorage = Depends(get_storage),
) -> dict[str, object]:
    families = storage.load_registry()
    remaining = [f for f in families if f["model_id"] != model_id]
    if len(remaining) == len(families):
        raise AppError("model_not_found", "Registered model not found.", status_code=404)
    storage.save_registry(remaining)
    return {"deleted": True, "model_id": model_id}
