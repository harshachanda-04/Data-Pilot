from __future__ import annotations

import difflib
import hashlib
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from app.core.config import Settings
from app.core.errors import AppError
from app.services.profiling_service import infer_column_type, profile_dataframe
from app.services.upload_service import read_stored_dataframe, serialize_cell
from app.storage.local_storage import LocalStorage

_CURRENCY_CLEAN_RE = re.compile(r"[,$\s%]")
_MAX_UNDO_STEPS = 10


def _clean_numeric_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype(str).str.strip().str.replace(_CURRENCY_CLEAN_RE, "", regex=True)
    cleaned = cleaned.where(series.notna() & (cleaned != ""), np.nan)
    return pd.to_numeric(cleaned, errors="coerce")


def _detect_wrong_types(df: pd.DataFrame) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        non_null = s.dropna()
        if len(non_null) < 5:
            continue
        str_vals = non_null.astype(str).str.strip()

        # Check numeric stored as text (e.g. "1,250", "$45.2", "12.5%")
        parsed_num = _clean_numeric_series(non_null)
        num_rate = float(parsed_num.notna().mean())
        if num_rate >= 0.85:
            issues.append(
                {
                    "column": str(col),
                    "current_type": str(s.dtype),
                    "suggested_type": "numeric",
                    "confidence": round(num_rate * 100.0, 1),
                    "sample_values": str_vals.head(4).tolist(),
                    "reason": f"{round(num_rate * 100.0, 1)}% of non-null values parse cleanly as numbers.",
                }
            )
            continue

        # Check boolean literals
        lower_unique = set(str_vals.str.lower().unique().tolist())
        if 1 <= len(lower_unique) <= 2 and lower_unique.issubset(
            {"true", "false", "yes", "no", "y", "n", "t", "f", "0", "1"}
        ):
            continue

        # Check datetime stored as text
        if str_vals.str.contains(r"[-/]", regex=True).mean() >= 0.7:
            parsed_dt = pd.to_datetime(non_null.head(200), errors="coerce", format="mixed")
            dt_rate = float(parsed_dt.notna().mean())
            if dt_rate >= 0.85:
                issues.append(
                    {
                        "column": str(col),
                        "current_type": str(s.dtype),
                        "suggested_type": "datetime",
                        "confidence": round(dt_rate * 100.0, 1),
                        "sample_values": str_vals.head(4).tolist(),
                        "reason": f"{round(dt_rate * 100.0, 1)}% of sampled values parse cleanly as dates.",
                    }
                )
    return issues


def _recommend_missing(df: pd.DataFrame) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    n_rows = max(len(df), 1)
    for col in df.columns:
        miss = int(df[col].isna().sum())
        if miss == 0:
            continue
        pct = round((miss / n_rows) * 100.0, 2)
        inferred = infer_column_type(df[col])

        if pct >= 50.0:
            strategy, reason = "drop_column", f"{pct}% missing — too sparse for reliable imputation."
        elif inferred == "numeric":
            num = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
            skew_v = float(stats.skew(num, bias=False)) if len(num) >= 3 and np.std(num) > 0 else 0.0
            if len(num) >= 4:
                q1, q3 = np.percentile(num, [25, 75])
                iqr = q3 - q1
                out_pct = float(np.mean((num < q1 - 1.5 * iqr) | (num > q3 + 1.5 * iqr)) * 100.0)
            else:
                out_pct = 0.0
            if abs(skew_v) >= 1.0 or out_pct >= 3.0:
                strategy = "median"
                reason = f"Skewed/outlier-prone (skew={skew_v:.2f}, outliers={out_pct:.1f}%); median is more robust than mean."
            else:
                strategy = "mean"
                reason = f"Nearly symmetric (skew={skew_v:.2f}, outliers={out_pct:.1f}%); mean preserves distribution center."
        elif pct >= 15.0:
            strategy = "constant"
            reason = f"{pct}% missing categorical values — explicit 'missing' label preserves missingness signal."
        else:
            strategy = "mode"
            reason = f"Low missingness ({pct}%) in categorical column — mode keeps existing category distribution."

        recs.append(
            {
                "column": str(col),
                "inferred_type": inferred,
                "missing_count": miss,
                "missing_pct": pct,
                "recommended_strategy": strategy,
                "reason": reason,
            }
        )
    recs.sort(key=lambda x: x["missing_pct"], reverse=True)
    return recs


def _detect_inconsistent_categories(df: pd.DataFrame) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for col in df.columns:
        if infer_column_type(df[col]) not in ("categorical", "boolean"):
            continue
        non_null = df[col].dropna().astype(str)
        unique_raw = non_null.unique().tolist()
        if len(unique_raw) < 2 or len(unique_raw) > 120:
            continue

        counts = non_null.value_counts().to_dict()
        mapping: dict[str, str] = {}
        reasons: list[str] = []

        # 1. Case / whitespace / hyphen normalization collisions
        norm_groups: dict[str, list[str]] = {}
        for val in unique_raw:
            key = re.sub(r"[\s_-]+", " ", val.strip().lower())
            norm_groups.setdefault(key, []).append(val)
        for vals in norm_groups.values():
            if len(vals) > 1:
                canonical = max(vals, key=lambda v: counts.get(v, 0))
                for v in vals:
                    if v != canonical:
                        mapping[v] = canonical
                reasons.append(f"{vals} → '{canonical}' (case/spacing)")

        # 2. Near-duplicate typo check on remaining canonical values
        canonicals = sorted(
            {mapping.get(v, v) for v in unique_raw},
            key=lambda v: counts.get(v, 0),
            reverse=True,
        )
        if 2 <= len(canonicals) <= 40:
            seen: set[str] = set()
            for i, c1 in enumerate(canonicals):
                if c1 in seen or len(c1) < 4:
                    continue
                for c2 in canonicals[i + 1 :]:
                    if c2 in seen or len(c2) < 4 or c1.lower() == c2.lower():
                        continue
                    sim = difflib.SequenceMatcher(None, c1.lower(), c2.lower()).ratio()
                    if sim >= 0.86:
                        mapping[c2] = c1
                        seen.add(c2)
                        reasons.append(f"'{c2}' → '{c1}' (similar, {int(sim * 100)}%)")

        if mapping:
            affected = int(sum(counts.get(k, 0) for k in mapping))
            issues.append(
                {
                    "column": str(col),
                    "mapping": mapping,
                    "affected_rows": affected,
                    "variants_found": len(mapping),
                    "examples": reasons[:5],
                }
            )
    return issues


def _history_dir(storage: LocalStorage, dataset_id: str) -> Path:
    d = storage.dataset_dir(dataset_id) / "history"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_history(storage: LocalStorage, dataset_id: str) -> list[dict[str, Any]]:
    idx = _history_dir(storage, dataset_id) / "index.json"
    if not idx.exists():
        return []
    try:
        return json.loads(idx.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []


def _save_history(storage: LocalStorage, dataset_id: str, items: list[dict[str, Any]]) -> None:
    idx = _history_dir(storage, dataset_id) / "index.json"
    idx.write_text(json.dumps(items, indent=2), encoding="utf-8")


def analyze_cleaning_issues(df: pd.DataFrame, storage: LocalStorage, dataset_id: str) -> dict[str, Any]:
    dup_mask = df.duplicated()
    dup_count = int(dup_mask.sum())
    dup_sample = [
        {str(k): serialize_cell(v) for k, v in row.items()}
        for row in df.loc[dup_mask].head(5).to_dict(orient="records")
    ]
    history = _load_history(storage, dataset_id)
    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "duplicates": {"count": dup_count, "sample_rows": dup_sample},
        "wrong_types": _detect_wrong_types(df),
        "missing_recommendations": _recommend_missing(df),
        "inconsistent_categories": _detect_inconsistent_categories(df),
        "undo_steps_available": len(history),
        "history": [
            {"step_id": h["step_id"], "summary": h["summary"], "applied_at": h["applied_at"]}
            for h in reversed(history)
        ],
    }


def apply_operations_to_df(
    df: pd.DataFrame, operations: list[dict[str, Any]]
) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    log: list[str] = []

    for op in operations:
        kind = op.get("kind")
        col = op.get("column")

        if kind == "drop_duplicates":
            before = len(out)
            out = out.drop_duplicates().reset_index(drop=True)
            removed = before - len(out)
            log.append(f"Removed {removed} duplicate row(s).")

        elif kind == "convert_type" and col in out.columns:
            target = op.get("target_type")
            if target == "numeric":
                out[col] = _clean_numeric_series(out[col])
                log.append(f"Converted '{col}' to numeric.")
            elif target == "datetime":
                out[col] = pd.to_datetime(out[col], errors="coerce", format="mixed")
                log.append(f"Converted '{col}' to datetime.")

        elif kind == "fill_missing" and col in out.columns:
            strategy = op.get("strategy", "median")
            miss_before = int(out[col].isna().sum())
            if strategy == "drop_column":
                out = out.drop(columns=[col])
                log.append(f"Dropped sparse column '{col}' ({miss_before} missing).")
            elif strategy == "drop_rows":
                out = out.dropna(subset=[col]).reset_index(drop=True)
                log.append(f"Dropped {miss_before} row(s) missing '{col}'.")
            elif strategy == "median":
                s = pd.to_numeric(out[col], errors="coerce")
                val = s.median()
                if not pd.isna(val):
                    out[col] = s.fillna(val)
                    log.append(f"Filled {miss_before} missing in '{col}' with median ({val:.4g}).")
            elif strategy == "mean":
                s = pd.to_numeric(out[col], errors="coerce")
                val = s.mean()
                if not pd.isna(val):
                    out[col] = s.fillna(val)
                    log.append(f"Filled {miss_before} missing in '{col}' with mean ({val:.4g}).")
            elif strategy == "mode":
                mode = out[col].dropna().mode()
                if not mode.empty:
                    out[col] = out[col].fillna(mode.iloc[0])
                    log.append(f"Filled {miss_before} missing in '{col}' with mode ('{mode.iloc[0]}').")
            elif strategy == "constant":
                fill_val = str(op.get("fill_value", "missing"))
                out[col] = out[col].fillna(fill_val)
                log.append(f"Filled {miss_before} missing in '{col}' with '{fill_val}'.")

        elif kind == "normalize_categories" and col in out.columns:
            mapping = op.get("mapping")
            if isinstance(mapping, dict) and mapping:
                replaced = int(out[col].astype(str).isin(mapping.keys()).sum())
                out[col] = out[col].map(lambda v: mapping.get(str(v), v) if pd.notna(v) else v)
                log.append(f"Standardized {replaced} value(s) in '{col}' across {len(mapping)} variant(s).")
            else:
                out[col] = out[col].map(lambda v: v.strip() if isinstance(v, str) else v)
                log.append(f"Trimmed whitespace in '{col}'.")

    return out, log


def preview_cleaning(df: pd.DataFrame, operations: list[dict[str, Any]]) -> dict[str, Any]:
    cleaned, log = apply_operations_to_df(df, operations)
    return {
        "rows_before": int(len(df)),
        "rows_after": int(len(cleaned)),
        "columns_before": int(len(df.columns)),
        "columns_after": int(len(cleaned.columns)),
        "missing_before": int(df.isna().sum().sum()),
        "missing_after": int(cleaned.isna().sum().sum()),
        "duplicates_before": int(df.duplicated().sum()),
        "duplicates_after": int(cleaned.duplicated().sum()),
        "changes": log,
        "before_columns": [str(c) for c in df.columns],
        "after_columns": [str(c) for c in cleaned.columns],
        "before_rows": [
            {str(k): serialize_cell(v) for k, v in row.items()}
            for row in df.head(10).to_dict(orient="records")
        ],
        "after_rows": [
            {str(k): serialize_cell(v) for k, v in row.items()}
            for row in cleaned.head(10).to_dict(orient="records")
        ],
    }


def _serialize_df(df: pd.DataFrame, ext: str) -> bytes:
    if ext == ".xlsx":
        buf = io.BytesIO()
        df.to_excel(buf, index=False)
        return buf.getvalue()
    return df.to_csv(index=False).encode("utf-8")


def apply_cleaning(
    dataset_id: str,
    operations: list[dict[str, Any]],
    storage: LocalStorage,
    settings: Settings,
) -> dict[str, Any]:
    if not operations:
        raise AppError("no_operations", "Select at least one cleaning operation to apply.", status_code=400)
    meta = storage.load_dataset_metadata(dataset_id)
    ext = meta.get("extension", ".csv")
    raw_path = storage.get_raw_dataset_path(dataset_id)
    df = read_stored_dataframe(storage, dataset_id, settings)

    cleaned, log = apply_operations_to_df(df, operations)
    if len(cleaned) == 0 or len(cleaned.columns) == 0:
        raise AppError("empty_result", "Cleaning would remove all rows or columns.", status_code=400)

    # Save undo snapshot of previous raw bytes before overwriting
    hdir = _history_dir(storage, dataset_id)
    history = _load_history(storage, dataset_id)
    step_id = f"step_{len(history) + 1}_{datetime.now(timezone.utc).strftime('%H%M%S')}"
    snap_name = f"{step_id}{ext}"
    (hdir / snap_name).write_bytes(raw_path.read_bytes())
    summary = log[0] if len(log) == 1 else f"{len(log)} cleaning operations applied"
    history.append(
        {
            "step_id": step_id,
            "snapshot": snap_name,
            "summary": summary,
            "changes": log,
            "applied_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    # Keep bounded history
    while len(history) > _MAX_UNDO_STEPS:
        old = history.pop(0)
        old_path = hdir / old["snapshot"]
        if old_path.exists():
            old_path.unlink()
    _save_history(storage, dataset_id, history)

    new_bytes = _serialize_df(cleaned, ext)
    raw_path.write_bytes(new_bytes)
    meta["size_bytes"] = len(new_bytes)
    meta["content_fingerprint"] = hashlib.sha256(new_bytes).hexdigest()
    meta["row_count"] = int(len(cleaned))
    meta["column_count"] = int(len(cleaned.columns))
    profile = profile_dataframe(meta, cleaned)
    meta["missing_cells"] = profile.missing_cells
    meta["duplicate_row_count"] = profile.duplicate_row_count
    storage.save_dataset_metadata(dataset_id, meta)

    return {
        "applied": True,
        "changes": log,
        "undo_steps_available": len(history),
        "profile": profile.model_dump(),
    }


def undo_cleaning(
    dataset_id: str,
    storage: LocalStorage,
    settings: Settings,
) -> dict[str, Any]:
    meta = storage.load_dataset_metadata(dataset_id)
    ext = meta.get("extension", ".csv")
    raw_path = storage.get_raw_dataset_path(dataset_id)
    hdir = _history_dir(storage, dataset_id)
    history = _load_history(storage, dataset_id)
    if not history:
        raise AppError("nothing_to_undo", "No previous cleaning step available to undo.", status_code=400)

    last = history.pop()
    snap_path = (hdir / last["snapshot"]).resolve()
    snap_path.relative_to(hdir.resolve())
    if not snap_path.exists():
        raise AppError("snapshot_missing", "Undo snapshot file is missing.", status_code=404)

    restored_bytes = snap_path.read_bytes()
    raw_path.write_bytes(restored_bytes)
    snap_path.unlink(missing_ok=True)
    _save_history(storage, dataset_id, history)

    meta["size_bytes"] = len(restored_bytes)
    meta["content_fingerprint"] = hashlib.sha256(restored_bytes).hexdigest()
    df = read_stored_dataframe(storage, dataset_id, settings)
    meta["row_count"] = int(len(df))
    meta["column_count"] = int(len(df.columns))
    profile = profile_dataframe(meta, df)
    meta["missing_cells"] = profile.missing_cells
    meta["duplicate_row_count"] = profile.duplicate_row_count
    storage.save_dataset_metadata(dataset_id, meta)

    return {
        "undone": True,
        "reverted_step": last["summary"],
        "undo_steps_available": len(history),
        "profile": profile.model_dump(),
    }
