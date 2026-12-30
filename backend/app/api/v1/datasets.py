from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, File, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.core.config import Settings
from app.core.errors import AppError
from app.ml.preprocessing import preview_preparation
from app.ml.task_detection import detect_task
from app.schemas.dataset import (
    DatasetListItem,
    DatasetProfile,
    PreviewResponse,
    TargetCheckRequest,
    TargetCheckResponse,
)
from app.schemas.experiment import PreparationPreviewRequest, PreparationPreviewResponse
from app.services.cleaning_service import (
    analyze_cleaning_issues,
    apply_cleaning,
    preview_cleaning,
    undo_cleaning,
)
from app.services.eda_service import compute_automated_eda
from app.services.merge_service import (
    analyze_compatibility,
    get_dataset_lineage,
    preview_combined_dataset,
    save_combined_dataset,
)
from app.services.profiling_service import compute_correlation_matrix, profile_dataframe
from app.services.upload_service import ingest_upload, read_stored_dataframe, serialize_cell
from app.storage.local_storage import LocalStorage

router = APIRouter(prefix="/datasets", tags=["datasets"])

_SAMPLE_FILES = {
    "classification": ("classification_sample.csv", "churn_classification_sample.csv"),
    "regression": ("regression_sample.csv", "housing_regression_sample.csv"),
}


def get_storage() -> LocalStorage:
    raise NotImplementedError


def get_settings() -> Settings:
    raise NotImplementedError


@router.get("", response_model=list[DatasetListItem])
def list_datasets(storage: LocalStorage = Depends(get_storage)) -> list[DatasetListItem]:
    items = storage.list_dataset_metadata()
    result: list[DatasetListItem] = []
    for meta in items:
        result.append(
            DatasetListItem(
                dataset_id=meta["dataset_id"],
                filename=meta["filename"],
                extension=meta["extension"],
                size_bytes=meta["size_bytes"],
                content_fingerprint=meta["content_fingerprint"],
                created_at=meta["created_at"],
                row_count=meta.get("row_count", 0),
                column_count=meta.get("column_count", 0),
                missing_cells=meta.get("missing_cells", 0),
                duplicate_row_count=meta.get("duplicate_row_count", 0),
            )
        )
    return result


@router.post("", response_model=DatasetProfile, status_code=201)
async def upload_dataset(
    file: UploadFile = File(...),
    storage: LocalStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> DatasetProfile:
    content = await file.read(settings.max_upload_bytes + 1)
    meta, df = ingest_upload(
        filename=file.filename or "dataset.csv",
        content=content,
        storage=storage,
        settings=settings,
    )
    profile = profile_dataframe(meta, df)
    meta["missing_cells"] = profile.missing_cells
    meta["duplicate_row_count"] = profile.duplicate_row_count
    storage.save_dataset_metadata(meta["dataset_id"], meta)
    return profile


@router.post("/sample/{sample_name}", response_model=DatasetProfile, status_code=201)
def load_sample_dataset(
    sample_name: str,
    storage: LocalStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> DatasetProfile:
    entry = _SAMPLE_FILES.get(sample_name)
    if not entry:
        raise AppError(
            "sample_not_found",
            f"Unknown sample dataset '{sample_name}'.",
            status_code=404,
            hint="Use 'classification' or 'regression'.",
        )
    src_file, display_name = entry
    path = settings.sample_data_dir / src_file
    if not path.exists():
        raise AppError("sample_missing", f"Sample file '{src_file}' is not available on disk.", status_code=404)
    meta, df = ingest_upload(
        filename=display_name,
        content=path.read_bytes(),
        storage=storage,
        settings=settings,
    )
    profile = profile_dataframe(meta, df)
    meta["missing_cells"] = profile.missing_cells
    meta["duplicate_row_count"] = profile.duplicate_row_count
    storage.save_dataset_metadata(meta["dataset_id"], meta)
    return profile


@router.get("/{dataset_id}", response_model=DatasetProfile)
def get_dataset_profile(
    dataset_id: str,
    storage: LocalStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> DatasetProfile:
    meta = storage.load_dataset_metadata(dataset_id)
    df = read_stored_dataframe(storage, dataset_id, settings)
    return profile_dataframe(meta, df)


@router.post("/{dataset_id}/profile", response_model=DatasetProfile)
def refresh_dataset_profile(
    dataset_id: str,
    storage: LocalStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> DatasetProfile:
    meta = storage.load_dataset_metadata(dataset_id)
    df = read_stored_dataframe(storage, dataset_id, settings)
    profile = profile_dataframe(meta, df)
    meta["missing_cells"] = profile.missing_cells
    meta["duplicate_row_count"] = profile.duplicate_row_count
    storage.save_dataset_metadata(dataset_id, meta)
    return profile


@router.get("/{dataset_id}/preview", response_model=PreviewResponse)
def get_dataset_preview(
    dataset_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=25, ge=1, le=200),
    storage: LocalStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> PreviewResponse:
    df = read_stored_dataframe(storage, dataset_id, settings)
    slice_df = df.iloc[offset : offset + limit]
    rows = [
        {str(k): serialize_cell(v) for k, v in row.items()}
        for row in slice_df.to_dict(orient="records")
    ]
    return PreviewResponse(
        dataset_id=dataset_id,
        columns=[str(c) for c in df.columns],
        rows=rows,
        total_rows=int(len(df)),
        offset=offset,
        limit=limit,
    )


@router.get("/{dataset_id}/correlations")
def get_dataset_correlations(
    dataset_id: str,
    storage: LocalStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> dict[str, object]:
    df = read_stored_dataframe(storage, dataset_id, settings)
    return compute_correlation_matrix(df)


@router.get("/{dataset_id}/eda")
def get_dataset_eda(
    dataset_id: str,
    storage: LocalStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> dict[str, object]:
    df = read_stored_dataframe(storage, dataset_id, settings)
    return compute_automated_eda(df)


class CleaningOpsRequest(BaseModel):
    operations: list[dict[str, object]]


@router.get("/{dataset_id}/cleaning/analyze")
def analyze_dataset_cleaning(
    dataset_id: str,
    storage: LocalStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> dict[str, object]:
    df = read_stored_dataframe(storage, dataset_id, settings)
    return analyze_cleaning_issues(df, storage, dataset_id)


@router.post("/{dataset_id}/cleaning/preview")
def preview_dataset_cleaning(
    dataset_id: str,
    payload: CleaningOpsRequest,
    storage: LocalStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> dict[str, object]:
    df = read_stored_dataframe(storage, dataset_id, settings)
    return preview_cleaning(df, payload.operations)


@router.post("/{dataset_id}/cleaning/apply")
def apply_dataset_cleaning(
    dataset_id: str,
    payload: CleaningOpsRequest,
    storage: LocalStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> dict[str, object]:
    return apply_cleaning(dataset_id, payload.operations, storage, settings)


@router.post("/{dataset_id}/cleaning/undo")
def undo_dataset_cleaning(
    dataset_id: str,
    storage: LocalStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> dict[str, object]:
    return undo_cleaning(dataset_id, storage, settings)


@router.get("/{dataset_id}/download")
def download_dataset(
    dataset_id: str,
    storage: LocalStorage = Depends(get_storage),
) -> FileResponse:
    meta = storage.load_dataset_metadata(dataset_id)
    path = storage.get_raw_dataset_path(dataset_id)
    ext = meta.get("extension", ".csv")
    media_type = (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        if ext == ".xlsx"
        else "text/csv; charset=utf-8"
    )
    return FileResponse(path=path, media_type=media_type, filename=meta.get("filename", f"dataset{ext}"))


@router.post("/{dataset_id}/target-check", response_model=TargetCheckResponse)
def check_target(
    dataset_id: str,
    payload: TargetCheckRequest,
    storage: LocalStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> TargetCheckResponse:
    df = read_stored_dataframe(storage, dataset_id, settings)
    return detect_task(df, payload.target_column)


@router.post("/{dataset_id}/preparation-preview", response_model=PreparationPreviewResponse)
def get_preparation_preview(
    dataset_id: str,
    payload: PreparationPreviewRequest,
    storage: LocalStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> PreparationPreviewResponse:
    df = read_stored_dataframe(storage, dataset_id, settings)
    return preview_preparation(df, payload)


class CompatibilityRequest(BaseModel):
    dataset_ids: list[str]


class MergeDatasetsRequest(BaseModel):
    dataset_ids: list[str]
    output_name: str = "combined_dataset.csv"
    mode: Literal["concat", "merge"] = "concat"
    align: Literal["union", "intersection"] = "union"
    add_source_column: bool = True
    join_key: str | None = None
    join_type: Literal["inner", "left", "right", "outer", "full"] = "inner"


@router.post("/compatibility")
def check_datasets_compatibility(
    payload: CompatibilityRequest,
    storage: LocalStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> dict[str, object]:
    named_dfs = [
        (did, storage.load_dataset_metadata(did)["filename"], read_stored_dataframe(storage, did, settings))
        for did in payload.dataset_ids
    ]
    return analyze_compatibility(named_dfs)


@router.post("/combine/preview")
def preview_combine(
    payload: MergeDatasetsRequest,
    storage: LocalStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> dict[str, object]:
    return preview_combined_dataset(
        dataset_ids=payload.dataset_ids,
        mode=payload.mode,
        storage=storage,
        settings=settings,
        align=payload.align,
        add_source_column=payload.add_source_column,
        join_key=payload.join_key,
        join_type=payload.join_type,
    )


@router.post("/combine", response_model=DatasetProfile, status_code=201)
@router.post("/merge", response_model=DatasetProfile, status_code=201)
def merge_datasets(
    payload: MergeDatasetsRequest,
    storage: LocalStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> DatasetProfile:
    meta, df = save_combined_dataset(
        dataset_ids=payload.dataset_ids,
        output_name=payload.output_name,
        mode=payload.mode,
        storage=storage,
        settings=settings,
        align=payload.align,
        add_source_column=payload.add_source_column,
        join_key=payload.join_key,
        join_type=payload.join_type,
    )
    return profile_dataframe(meta, df)


@router.get("/{dataset_id}/lineage")
def dataset_lineage(
    dataset_id: str,
    storage: LocalStorage = Depends(get_storage),
) -> dict[str, object]:
    return get_dataset_lineage(dataset_id, storage)


@router.delete("/{dataset_id}")
def delete_dataset(
    dataset_id: str,
    storage: LocalStorage = Depends(get_storage),
) -> dict[str, object]:
    removed_exps = storage.delete_experiments_for_dataset(dataset_id)
    storage.delete_dataset(dataset_id)
    return {"deleted": True, "dataset_id": dataset_id, "removed_experiments": removed_exps}
