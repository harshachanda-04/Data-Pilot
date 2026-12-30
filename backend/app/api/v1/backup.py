from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import Response

from app.core.config import Settings
from app.services.backup_service import (
    MAX_BACKUP_BYTES,
    export_workspace_zip,
    import_workspace_zip,
    workspace_counts,
)
from app.storage.local_storage import LocalStorage

router = APIRouter(prefix="/backup", tags=["backup"])


def get_storage() -> LocalStorage:
    raise NotImplementedError


def get_settings() -> Settings:
    raise NotImplementedError


@router.get("/status")
def get_backup_status(
    storage: LocalStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> dict[str, object]:
    return {
        "storage_mode": settings.storage_mode,
        "persistent": settings.storage_mode == "local",
        "counts": workspace_counts(storage),
        "note": (
            "Local persistent storage enabled — files persist across restarts on your computer."
            if settings.storage_mode == "local"
            else "Temporary server storage — uploaded datasets, trained models, and history can be lost when the server restarts. Export a ZIP backup regularly."
        ),
    }


@router.get("/export")
def export_backup(storage: LocalStorage = Depends(get_storage)) -> Response:
    payload, _ = export_workspace_zip(storage)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"datapilot_backup_{stamp}.zip"
    return Response(
        content=payload,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/import")
async def import_backup(
    file: UploadFile = File(...),
    overwrite: bool = Form(default=True),
    storage: LocalStorage = Depends(get_storage),
) -> dict[str, object]:
    content = await file.read(MAX_BACKUP_BYTES + 1)
    return import_workspace_zip(storage=storage, content=content, overwrite=overwrite)
