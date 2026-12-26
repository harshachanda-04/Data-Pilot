from __future__ import annotations

from pathlib import Path

from typing import Any

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
import json
import joblib
import pandas as pd

from app.core.errors import AppError
from app.ml.dashboard_html import build_training_dashboard_html
from app.ml.experiment_runner import ExperimentManager
from app.ml.model_registry import list_model_catalog
from app.ml.notebook_export import build_notebook_dict
from app.schemas.experiment import (
    ArtifactInfo,
    ExperimentConfig,
    ExperimentResponse,
    OperationEvent,
)
from app.storage.local_storage import LocalStorage

router = APIRouter(tags=["experiments"])


def get_manager() -> ExperimentManager:
    raise NotImplementedError


def get_storage() -> LocalStorage:
    raise NotImplementedError


@router.get("/models")
def get_available_models(
    task_type: str | None = Query(default=None, pattern="^(classification|regression)$"),
    include_unavailable: bool = Query(default=False),
) -> list[dict[str, object]]:
    items = list_model_catalog(task_type)
    return items if include_unavailable else [m for m in items if m["available"]]


@router.post("/experiments", response_model=ExperimentResponse, status_code=201)
def create_experiment(
    config: ExperimentConfig,
    manager: ExperimentManager = Depends(get_manager),
) -> ExperimentResponse:
    return manager.create_and_start(config, synchronous=False)


@router.get("/experiments", response_model=list[ExperimentResponse])
def list_experiments(
    dataset_id: str | None = Query(default=None),
    manager: ExperimentManager = Depends(get_manager),
) -> list[ExperimentResponse]:
    return manager.list_experiments(dataset_id=dataset_id)


@router.get("/experiments/{experiment_id}", response_model=ExperimentResponse)
def get_experiment(
    experiment_id: str,
    manager: ExperimentManager = Depends(get_manager),
) -> ExperimentResponse:
    return manager.get_experiment(experiment_id)


@router.post("/experiments/{experiment_id}/cancel", response_model=ExperimentResponse)
def cancel_experiment(
    experiment_id: str,
    manager: ExperimentManager = Depends(get_manager),
) -> ExperimentResponse:
    return manager.cancel(experiment_id)


@router.get("/experiments/{experiment_id}/events", response_model=list[OperationEvent])
def get_experiment_events(
    experiment_id: str,
    manager: ExperimentManager = Depends(get_manager),
) -> list[OperationEvent]:
    return manager.get_events(experiment_id)


@router.get("/experiments/{experiment_id}/leaderboard")
def get_experiment_leaderboard(
    experiment_id: str,
    manager: ExperimentManager = Depends(get_manager),
) -> dict[str, object]:
    exp = manager.get_experiment(experiment_id)
    return {
        "experiment_id": exp.experiment_id,
        "status": exp.status,
        "task_type": exp.config.task_type,
        "primary_metric": exp.primary_metric,
        "validation_strategy": exp.validation_strategy,
        "selected_model_key": exp.selected_model_key,
        "selected_model_name": exp.selected_model_name,
        "train_row_count": exp.train_row_count,
        "holdout_row_count": exp.holdout_row_count,
        "models": [m.model_dump() for m in exp.models],
        "confusion_matrix": exp.confusion_matrix.model_dump() if exp.confusion_matrix else None,
        "regression_diagnostic": exp.regression_diagnostic.model_dump() if exp.regression_diagnostic else None,
        "feature_importances": [f.model_dump() for f in exp.feature_importances],
    }


@router.get("/experiments/{experiment_id}/dashboard")
def get_experiment_dashboard(
    experiment_id: str,
    manager: ExperimentManager = Depends(get_manager),
) -> Response:
    exp = manager.get_experiment(experiment_id)
    events = manager.get_events(experiment_id)
    return Response(
        content=build_training_dashboard_html(exp, events),
        media_type="text/html; charset=utf-8",
    )


@router.get("/experiments/{experiment_id}/notebook")
def get_experiment_notebook(
    experiment_id: str,
    manager: ExperimentManager = Depends(get_manager),
) -> dict[str, object]:
    exp = manager.get_experiment(experiment_id)
    events = manager.get_events(experiment_id)
    nb = build_notebook_dict(exp, events)
    return {
        "experiment_id": exp.experiment_id,
        "filename": f"datapilot_{exp.experiment_id}_notebook.ipynb",
        "dataset_filename": exp.dataset_filename,
        "target_column": exp.config.target_column,
        "selected_model_name": exp.selected_model_name,
        "notebook": nb,
    }


@router.get("/experiments/{experiment_id}/notebook/download")
def download_experiment_notebook(
    experiment_id: str,
    manager: ExperimentManager = Depends(get_manager),
) -> Response:
    exp = manager.get_experiment(experiment_id)
    events = manager.get_events(experiment_id)
    filename = f"datapilot_{exp.experiment_id}_notebook.ipynb"
    content = json.dumps(build_notebook_dict(exp, events), indent=2)
    return Response(
        content=content,
        media_type="application/x-ipynb+json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/experiments/{experiment_id}/artifacts", response_model=list[ArtifactInfo])
def get_experiment_artifacts(
    experiment_id: str,
    manager: ExperimentManager = Depends(get_manager),
) -> list[ArtifactInfo]:
    return manager.get_experiment(experiment_id).artifacts


class PredictRequest(BaseModel):
    row: dict[str, Any]


@router.delete("/experiments/{experiment_id}")
def delete_experiment(
    experiment_id: str,
    storage: LocalStorage = Depends(get_storage),
) -> dict[str, object]:
    storage.delete_experiment(experiment_id)
    return {"deleted": True, "experiment_id": experiment_id}


@router.post("/experiments/{experiment_id}/predict")
def predict_single_row(
    experiment_id: str,
    payload: PredictRequest,
    manager: ExperimentManager = Depends(get_manager),
    storage: LocalStorage = Depends(get_storage),
) -> dict[str, object]:
    exp = manager.get_experiment(experiment_id)
    if exp.status != "COMPLETED":
        raise AppError("experiment_not_ready", "Experiment has not completed yet.", status_code=400)
    pipe_art = next((a for a in exp.artifacts if a.kind == "pipeline"), None)
    if not pipe_art:
        raise AppError("artifact_not_found", "Fitted pipeline artifact is missing.", status_code=404)
    idx = storage.load_artifact_index(pipe_art.artifact_id)
    pipe_path = Path(idx["path"]).resolve()
    try:
        pipe_path.relative_to(storage.root.resolve())
    except ValueError as exc:
        raise AppError("path_error", "Invalid artifact path.", status_code=400) from exc
    if not pipe_path.exists():
        raise AppError("artifact_not_found", "Pipeline file no longer exists on disk.", status_code=404)

    features = exp.config.included_features or []
    row_data: dict[str, Any] = {}
    for col in features:
        val = payload.row.get(col)
        row_data[col] = None if val == "" else val
    frame = pd.DataFrame([row_data])

    # Load only the trusted pipeline created by this local app inside storage.root
    pipeline = joblib.load(pipe_path)
    pre = pipeline.named_steps.get("preprocessor")
    if pre is not None:
        for name, _, cols in pre.transformers_:
            if name.startswith("num_"):
                for col in cols:
                    if col in frame.columns:
                        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    pred = pipeline.predict(frame)[0]
    pred_val = pred.item() if hasattr(pred, "item") else pred

    probabilities: list[dict[str, object]] = []
    if exp.config.task_type == "classification" and hasattr(pipeline, "predict_proba"):
        try:
            probs = pipeline.predict_proba(frame)[0]
            classes = list(pipeline.named_steps["model"].classes_)
            probabilities = sorted(
                [{"label": str(cls), "probability": round(float(p), 4)} for cls, p in zip(classes, probs)],
                key=lambda x: x["probability"],
                reverse=True,
            )
        except Exception:
            probabilities = []

    return {
        "experiment_id": experiment_id,
        "task_type": exp.config.task_type,
        "target_column": exp.config.target_column,
        "prediction": round(float(pred_val), 4) if exp.config.task_type == "regression" else str(pred_val),
        "probabilities": probabilities,
        "selected_model_name": exp.selected_model_name,
    }


@router.get("/artifacts/{artifact_id}/download")
def download_artifact(
    artifact_id: str,
    storage: LocalStorage = Depends(get_storage),
) -> FileResponse:
    idx = storage.load_artifact_index(artifact_id)
    file_path = Path(idx["path"]).resolve()
    try:
        file_path.relative_to(storage.root.resolve())
    except ValueError as exc:
        raise AppError("path_error", "Invalid artifact path.", status_code=400) from exc
    if not file_path.exists():
        raise AppError("artifact_not_found", "Artifact file no longer exists on disk.", status_code=404)
    return FileResponse(
        path=file_path,
        media_type=idx.get("media_type", "application/octet-stream"),
        filename=idx.get("filename", file_path.name),
    )
