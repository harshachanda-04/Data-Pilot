from __future__ import annotations

import hashlib
import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from app.core.config import Settings
from app.core.errors import AppError
from app.storage.local_storage import LocalStorage, generate_id, sanitize_display_filename

ALLOWED_EXTENSIONS = {".csv", ".xlsx"}
_XLSX_MAGIC = b"PK\x03\x04"
_BINARY_DANGEROUS_MAGICS = (
    b"\x80\x02",  # pickle proto 2
    b"\x80\x03",  # pickle proto 3
    b"\x80\x04",  # pickle proto 4
    b"\x80\x05",  # pickle proto 5
    b"MZ",        # PE executable
    b"\x7fELF",   # ELF executable
)


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_file_content(filename: str, content: bytes, settings: Settings) -> tuple[str, str]:
    safe_name = sanitize_display_filename(filename)
    ext = Path(safe_name).suffix.lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise AppError(
            "unsupported_format",
            f"Unsupported file format '{ext or 'none'}'. Upload a .csv or .xlsx file.",
            status_code=400,
            hint="Export your spreadsheet as CSV or XLSX before uploading.",
        )

    if len(content) == 0:
        raise AppError(
            "empty_file",
            "The uploaded file is empty.",
            status_code=400,
            hint="Choose a non-empty CSV or XLSX file containing headers and rows.",
        )

    if len(content) > settings.max_upload_bytes:
        raise AppError(
            "file_too_large",
            f"File exceeds the maximum allowed size of {settings.max_upload_mb} MB.",
            status_code=413,
            hint="Filter rows or remove unused columns, then upload again.",
        )

    if ext == ".xlsx" and not content.startswith(_XLSX_MAGIC):
        raise AppError(
            "invalid_xlsx",
            "File has an .xlsx extension but is not a valid XLSX archive.",
            status_code=400,
            hint="Re-save the workbook as a standard Excel Workbook (.xlsx) or CSV.",
        )

    if ext == ".csv":
        if content.startswith(_BINARY_DANGEROUS_MAGICS) or b"\x00" in content[:4096]:
            raise AppError(
                "invalid_csv",
                "File content looks binary rather than plain-text CSV.",
                status_code=400,
                hint="Upload a UTF-8 or Latin-1 encoded CSV file.",
            )

    return safe_name, ext


def parse_dataframe(content: bytes, ext: str, settings: Settings) -> pd.DataFrame:
    try:
        if ext == ".csv":
            try:
                text = content.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = content.decode("latin-1")
            df = pd.read_csv(io.StringIO(text), low_memory=False)
        else:
            df = pd.read_excel(io.BytesIO(content), engine="openpyxl")
    except Exception as exc:
        raise AppError(
            "parse_failed",
            f"Could not parse the uploaded {ext} file.",
            status_code=400,
            hint="Check that the file has a valid header row and consistent delimiters.",
        ) from exc

    if df.empty or len(df.columns) == 0:
        raise AppError(
            "empty_dataset",
            "The dataset has no data rows or columns.",
            status_code=400,
            hint="Ensure the file includes a header row and at least one data row.",
        )

    # Normalize column names to trimmed unique strings
    raw_cols = [str(c).strip() or f"column_{i + 1}" for i, c in enumerate(df.columns)]
    seen: dict[str, int] = {}
    unique_cols: list[str] = []
    for col in raw_cols:
        count = seen.get(col, 0)
        unique_cols.append(col if count == 0 else f"{col}_{count + 1}")
        seen[col] = count + 1
    df.columns = unique_cols

    if len(df) > settings.max_rows:
        raise AppError(
            "too_many_rows",
            f"Dataset has {len(df):,} rows, exceeding the limit of {settings.max_rows:,} rows.",
            status_code=413,
            hint="Sample or filter the dataset before uploading.",
        )

    if len(df.columns) > settings.max_cols:
        raise AppError(
            "too_many_columns",
            f"Dataset has {len(df.columns)} columns, exceeding the limit of {settings.max_cols} columns.",
            status_code=413,
            hint="Drop unused columns before uploading.",
        )

    return df


def read_stored_dataframe(storage: LocalStorage, dataset_id: str, settings: Settings) -> pd.DataFrame:
    meta = storage.load_dataset_metadata(dataset_id)
    path = storage.get_raw_dataset_path(dataset_id)
    return parse_dataframe(path.read_bytes(), meta["extension"], settings)


def ingest_upload(
    *,
    filename: str,
    content: bytes,
    storage: LocalStorage,
    settings: Settings,
) -> tuple[dict[str, Any], pd.DataFrame]:
    safe_name, ext = validate_file_content(filename, content, settings)
    df = parse_dataframe(content, ext, settings)
    dataset_id = generate_id()
    fingerprint = compute_sha256(content)
    created_at = datetime.now(timezone.utc).isoformat()

    storage.save_raw_dataset(dataset_id, ext, content)
    metadata: dict[str, Any] = {
        "dataset_id": dataset_id,
        "filename": safe_name,
        "extension": ext,
        "size_bytes": len(content),
        "content_fingerprint": fingerprint,
        "created_at": created_at,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
    }
    storage.save_dataset_metadata(dataset_id, metadata)
    return metadata, df


def serialize_cell(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value
