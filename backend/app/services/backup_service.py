from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from app.core.errors import AppError
from app.storage.local_storage import LocalStorage

ALLOWED_ROOT_DIRS = ("datasets", "experiments", "artifacts", "predictions", "registry")
MANIFEST_NAME = "backup_manifest.json"
MAX_BACKUP_BYTES = 50 * 1024 * 1024
MAX_EXTRACTED_BYTES = 100 * 1024 * 1024
MAX_ARCHIVE_FILES = 500


def workspace_counts(storage: LocalStorage) -> dict[str, int]:
    return {
        "datasets": len(storage.list_dataset_metadata()),
        "experiments": len(storage.list_experiments()),
        "registry_models": len(storage.load_registry()),
        "prediction_history": len(storage.load_prediction_history()),
    }


def export_workspace_zip(storage: LocalStorage) -> tuple[bytes, dict[str, Any]]:
    counts = workspace_counts(storage)
    buf = io.BytesIO()
    file_entries: list[str] = []

    with storage._io_lock, zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for top in ALLOWED_ROOT_DIRS:
            base = storage.root / top
            if not base.exists():
                continue
            for p in sorted(base.rglob("*")):
                if not p.is_file() or p.is_symlink() or p.name.endswith(".tmp"):
                    continue
                rel = p.relative_to(storage.root).as_posix()
                zf.write(p, arcname=rel)
                file_entries.append(rel)

        manifest = {
            "format": "datapilot-backup-v1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "counts": counts,
            "file_count": len(file_entries),
        }
        zf.writestr(MANIFEST_NAME, json.dumps(manifest, indent=2))

    return buf.getvalue(), manifest


def _is_safe_rel_path(member_name: str) -> PurePosixPath | None:
    if not member_name or member_name.endswith("/"):
        return None
    if "\x00" in member_name or "\\" in member_name:
        raise AppError("invalid_backup", "Backup archive contains invalid path characters.", status_code=400)
    pp = PurePosixPath(member_name)
    if pp.is_absolute() or ".." in pp.parts or len(pp.parts) == 0:
        raise AppError("invalid_backup", "Backup archive contains unsafe relative path.", status_code=400)
    if pp.parts[0] != MANIFEST_NAME and pp.parts[0] not in ALLOWED_ROOT_DIRS:
        raise AppError(
            "invalid_backup",
            f"Unexpected top-level entry '{pp.parts[0]}' in backup archive.",
            status_code=400,
        )
    return pp


def _rewrite_restored_paths(storage: LocalStorage) -> None:
    """Re-root stored absolute file paths so backups restore cleanly across Windows/Linux/Render."""
    for idx_file in storage.artifacts_dir.glob("*.json"):
        try:
            data = json.loads(idx_file.read_text(encoding="utf-8"))
            exp_id = data.get("experiment_id")
            filename = data.get("filename")
            if exp_id and filename:
                candidate = storage.artifact_file_path(exp_id, filename)
                if candidate.exists():
                    data["path"] = str(candidate)
                    idx_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except (OSError, json.JSONDecodeError, AppError):
            continue

    jobs_dir = storage.predictions_dir / "jobs"
    if jobs_dir.exists():
        for meta_file in jobs_dir.glob("*/meta.json"):
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                filename = data.get("filename")
                if filename:
                    candidate = (meta_file.parent / Path(filename).name).resolve()
                    candidate.relative_to(storage.root.resolve())
                    if candidate.exists():
                        data["path"] = str(candidate)
                        meta_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
            except (OSError, json.JSONDecodeError, ValueError):
                continue


def import_workspace_zip(
    storage: LocalStorage,
    content: bytes,
    overwrite: bool = True,
) -> dict[str, Any]:
    if not content:
        raise AppError("empty_file", "Uploaded backup archive is empty.", status_code=400)
    if len(content) > MAX_BACKUP_BYTES:
        raise AppError(
            "backup_too_large",
            f"Backup archive exceeds {MAX_BACKUP_BYTES // (1024 * 1024)} MB limit.",
            status_code=413,
        )
    if not content.startswith(b"PK"):
        raise AppError("invalid_backup", "File is not a valid ZIP backup archive.", status_code=400)

    try:
        zf = zipfile.ZipFile(io.BytesIO(content), mode="r")
    except zipfile.BadZipFile as exc:
        raise AppError("invalid_backup", "Backup ZIP archive is corrupted.", status_code=400) from exc

    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ARCHIVE_FILES:
            raise AppError("invalid_backup", "Backup archive contains too many files.", status_code=400)

        if MANIFEST_NAME not in zf.namelist():
            raise AppError(
                "invalid_backup",
                "Missing backup_manifest.json — not a DataPilot AI workspace backup.",
                status_code=400,
            )

        manifest = json.loads(zf.read(MANIFEST_NAME).decode("utf-8"))
        if manifest.get("format") != "datapilot-backup-v1":
            raise AppError("invalid_backup", "Unsupported backup format version.", status_code=400)

        total_extracted = 0
        restored_files = 0
        skipped_files = 0
        planned: list[tuple[zipfile.ZipInfo, Path]] = []

        for info in infos:
            # Skip symlink entries (UNIX mode bits stored in high 16 bits of external_attr)
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise AppError("invalid_backup", "Backup archive must not contain symlinks.", status_code=400)
            pp = _is_safe_rel_path(info.filename)
            if pp is None or pp.parts[0] == MANIFEST_NAME:
                continue
            total_extracted += info.file_size
            if total_extracted > MAX_EXTRACTED_BYTES:
                raise AppError(
                    "invalid_backup",
                    f"Extracted backup exceeds {MAX_EXTRACTED_BYTES // (1024 * 1024)} MB safety cap.",
                    status_code=413,
                )
            dest = (storage.root.joinpath(*pp.parts)).resolve()
            try:
                dest.relative_to(storage.root.resolve())
            except ValueError as exc:
                raise AppError("invalid_backup", "Backup path escapes storage root.", status_code=400) from exc
            planned.append((info, dest))

        with storage._io_lock:
            for info, dest in planned:
                if dest.exists() and not overwrite:
                    skipped_files += 1
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src:
                    dest.write_bytes(src.read())
                restored_files += 1
            _rewrite_restored_paths(storage)

    return {
        "restored": True,
        "restored_files": restored_files,
        "skipped_files": skipped_files,
        "overwrite": overwrite,
        "workspace_counts": workspace_counts(storage),
        "manifest_created_at": manifest.get("created_at"),
    }
