"""Inspect schema/key compatibility across multiple datasets and combine them safely."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

import pandas as pd

from app.core.config import Settings
from app.core.errors import AppError
from app.services.upload_service import compute_sha256, read_stored_dataframe
from app.storage.local_storage import LocalStorage, generate_id, sanitize_display_filename

JoinType = Literal["inner", "left", "outer"]
ConcatAlign = Literal["union", "intersection"]


def analyze_compatibility(
    named_dfs: list[tuple[str, str, pd.DataFrame]],
) -> dict[str, Any]:
    """Compare column overlap and candidate join keys across 2+ loaded datasets."""
    if len(named_dfs) < 2:
        raise AppError("need_multiple_datasets", "Select at least two datasets to compare.", status_code=400)

    col_sets = [set(str(c) for c in df.columns) for _, _, df in named_dfs]
    common_cols = sorted(set.intersection(*col_sets))
    all_cols = sorted(set.union(*col_sets))
    schema_ratio = len(common_cols) / max(len(all_cols), 1)

    # Candidate join keys: shared columns with non-trivial overlap between first two tables
    candidates: list[dict[str, Any]] = []
    if len(common_cols) > 0:
        base_df = named_dfs[0][2]
        for col in common_cols:
            base_vals = set(base_df[col].dropna().astype(str).unique().tolist())
            if not base_vals:
                continue
            overlaps = []
            for _, _, other_df in named_dfs[1:]:
                other_vals = set(other_df[col].dropna().astype(str).unique().tolist())
                if not other_vals:
                    overlaps.append(0.0)
                else:
                    inter = len(base_vals & other_vals)
                    overlaps.append(inter / max(min(len(base_vals), len(other_vals)), 1))
            min_overlap = min(overlaps)
            unique_ratio = len(base_vals) / max(len(base_df[col].dropna()), 1)
            lower = col.lower()
            is_id_name = lower == "id" or lower.endswith("_id") or lower.startswith("id_")
            if min_overlap > 0 and (unique_ratio >= 0.4 or is_id_name):
                candidates.append(
                    {
                        "column": col,
                        "overlap_pct": round(min_overlap * 100.0, 1),
                        "unique_ratio": round(unique_ratio, 2),
                        "looks_like_key": is_id_name or unique_ratio >= 0.9,
                    }
                )
    candidates.sort(key=lambda c: (c["looks_like_key"], c["overlap_pct"]), reverse=True)

    if schema_ratio >= 0.75:
        recommended_mode = "concat"
        summary = (
            f"High schema match ({len(common_cols)}/{len(all_cols)} shared columns). "
            f"Recommended: stack rows vertically (concat)."
        )
    elif candidates:
        best = candidates[0]
        recommended_mode = "merge"
        summary = (
            f"Found shared key candidate '{best['column']}' ({best['overlap_pct']}% overlap). "
            f"Recommended: join tables on '{best['column']}'."
        )
    else:
        recommended_mode = "concat"
        summary = (
            f"Limited schema overlap ({len(common_cols)}/{len(all_cols)} shared columns). "
            f"Choose common columns to stack, or pick a matching join key."
        )

    return {
        "dataset_count": len(named_dfs),
        "common_columns": common_cols,
        "all_columns": all_cols,
        "schema_overlap_pct": round(schema_ratio * 100.0, 1),
        "candidate_keys": candidates[:8],
        "recommended_mode": recommended_mode,
        "summary": summary,
    }


def combine_dataframes(
    named_dfs: list[tuple[str, str, pd.DataFrame]],
    *,
    mode: Literal["concat", "merge"],
    settings: Settings,
    align: ConcatAlign = "union",
    add_source_column: bool = True,
    join_key: str | None = None,
    join_type: JoinType = "inner",
) -> pd.DataFrame:
    """Safely stack or join multiple DataFrames while enforcing row/column limits."""
    if len(named_dfs) < 2:
        raise AppError("need_multiple_datasets", "Select at least two datasets to combine.", status_code=400)

    if mode == "concat":
        frames = []
        common_cols = sorted(set.intersection(*(set(df.columns) for _, _, df in named_dfs)))
        if align == "intersection" and not common_cols:
            raise AppError(
                "no_common_columns",
                "Selected datasets share no common columns to stack.",
                status_code=400,
                hint="Switch alignment to 'union' to keep all columns, or choose matching files.",
            )
        for _, fname, df in named_dfs:
            part = df[common_cols].copy() if align == "intersection" else df.copy()
            if add_source_column and "_source_file" not in part.columns:
                part["_source_file"] = fname
            frames.append(part)
        combined = pd.concat(frames, ignore_index=True, sort=False)
    else:
        if not join_key:
            raise AppError("missing_join_key", "Choose a shared key column to join datasets.", status_code=400)
        for _, fname, df in named_dfs:
            if join_key not in df.columns:
                raise AppError(
                    "join_key_missing",
                    f"Key column '{join_key}' was not found in '{fname}'.",
                    status_code=400,
                )
        combined = named_dfs[0][2].copy()
        combined[join_key] = combined[join_key].astype(str)
        for idx, (_, fname, df) in enumerate(named_dfs[1:], start=2):
            right = df.copy()
            right[join_key] = right[join_key].astype(str)
            # Estimate worst-case cardinality before exploding memory on bad M:N keys
            if len(combined) * len(right) > settings.max_rows * 200:
                left_dups = combined[join_key].duplicated().any()
                right_dups = right[join_key].duplicated().any()
                if left_dups and right_dups:
                    raise AppError(
                        "many_to_many_join_blocked",
                        f"Both tables contain duplicate values in '{join_key}', which could cause a huge cartesian join.",
                        status_code=400,
                        hint="Pick a unique identifier key column.",
                    )
            combined = pd.merge(
                combined,
                right,
                on=join_key,
                how=join_type,
                suffixes=("", f"_ds{idx}"),
            )

    if combined.empty:
        raise AppError(
            "empty_combined_dataset",
            "Combining the selected datasets produced 0 rows.",
            status_code=400,
            hint="Try 'left' or 'outer' join, or verify that key values match across files.",
        )
    if len(combined) > settings.max_rows:
        raise AppError(
            "too_many_rows",
            f"Combined dataset has {len(combined):,} rows, exceeding the limit of {settings.max_rows:,}.",
            status_code=413,
            hint="Use an 'inner' join or upload smaller slices.",
        )
    if len(combined.columns) > settings.max_cols:
        raise AppError(
            "too_many_columns",
            f"Combined dataset has {len(combined.columns)} columns, exceeding the limit of {settings.max_cols}.",
            status_code=413,
            hint="Use 'intersection' alignment or exclude extra columns.",
        )
    return combined


def save_combined_dataset(
    *,
    dataset_ids: list[str],
    output_name: str,
    mode: Literal["concat", "merge"],
    storage: LocalStorage,
    settings: Settings,
    align: ConcatAlign = "union",
    add_source_column: bool = True,
    join_key: str | None = None,
    join_type: JoinType = "inner",
) -> tuple[dict[str, Any], pd.DataFrame]:
    named_dfs = [
        (did, storage.load_dataset_metadata(did)["filename"], read_stored_dataframe(storage, did, settings))
        for did in dataset_ids
    ]
    combined = combine_dataframes(
        named_dfs,
        mode=mode,
        settings=settings,
        align=align,
        add_source_column=add_source_column,
        join_key=join_key,
        join_type=join_type,
    )
    csv_bytes = combined.to_csv(index=False).encode("utf-8")
    safe_name = sanitize_display_filename(output_name if output_name.lower().endswith(".csv") else f"{output_name}.csv")
    dataset_id = generate_id()
    storage.save_raw_dataset(dataset_id, ".csv", csv_bytes)
    meta: dict[str, Any] = {
        "dataset_id": dataset_id,
        "filename": safe_name,
        "extension": ".csv",
        "size_bytes": len(csv_bytes),
        "content_fingerprint": compute_sha256(csv_bytes),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "row_count": int(len(combined)),
        "column_count": int(len(combined.columns)),
        "missing_cells": int(combined.isna().sum().sum()),
        "duplicate_row_count": int(combined.duplicated().sum()),
        "source_dataset_ids": dataset_ids,
        "combine_mode": mode,
    }
    storage.save_dataset_metadata(dataset_id, meta)
    return meta, combined
