from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from app.schemas.dataset import (
    ColumnProfile,
    DatasetProfile,
    DataWarning,
    HistogramBin,
    InferredType,
    NumericStats,
    ValueCount,
)


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, 4)


def infer_column_type(series: pd.Series) -> InferredType:
    non_null = series.dropna()
    if len(non_null) == 0:
        return "categorical"

    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    if pd.api.types.is_numeric_dtype(series):
        unique_vals = set(non_null.unique().tolist())
        if len(unique_vals) <= 2 and unique_vals.issubset({0, 1, 0.0, 1.0}):
            return "boolean"
        return "numeric"

    # String / object columns: detect boolean literals or free text
    as_str = non_null.astype(str).str.strip()
    lower_unique = set(as_str.str.lower().unique().tolist())
    if len(lower_unique) <= 2 and lower_unique.issubset({"true", "false", "yes", "no", "y", "n", "t", "f"}):
        return "boolean"

    avg_len = as_str.str.len().mean()
    unique_ratio = non_null.nunique(dropna=True) / max(len(non_null), 1)
    if avg_len > 35 and unique_ratio > 0.6:
        return "text"

    return "categorical"


def _build_histogram(series: pd.Series, bins: int = 12) -> list[HistogramBin]:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) == 0:
        return []
    if clean.nunique() == 1:
        v = float(clean.iloc[0])
        return [HistogramBin(label=f"{v:g}", low=v, high=v, count=int(len(clean)))]
    n_bins = min(bins, max(4, int(clean.nunique())))
    counts, edges = np.histogram(clean.to_numpy(dtype=float), bins=n_bins)
    result: list[HistogramBin] = []
    for i, count in enumerate(counts):
        low = float(edges[i])
        high = float(edges[i + 1])
        result.append(
            HistogramBin(
                label=f"{low:.2g}–{high:.2g}",
                low=round(low, 4),
                high=round(high, 4),
                count=int(count),
            )
        )
    return result


def profile_dataframe(metadata: dict[str, Any], df: pd.DataFrame) -> DatasetProfile:
    row_count = int(len(df))
    col_count = int(len(df.columns))
    total_cells = max(row_count * col_count, 1)
    missing_cells = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    warnings: list[DataWarning] = []
    columns: list[ColumnProfile] = []

    if duplicate_rows > 0:
        warnings.append(
            DataWarning(
                code="duplicate_rows",
                severity="warning",
                message=f"Found {duplicate_rows} exact duplicate row(s). Removal is optional in Preparation.",
            )
        )

    for col in df.columns:
        series = df[col]
        inferred = infer_column_type(series)
        missing_count = int(series.isna().sum())
        non_null_count = row_count - missing_count
        missing_pct = round((missing_count / max(row_count, 1)) * 100.0, 2)
        unique_count = int(series.nunique(dropna=True))
        col_warnings: list[str] = []

        if unique_count <= 1 and non_null_count > 0:
            msg = "Constant column (only 1 unique non-null value); provides no predictive signal."
            col_warnings.append(msg)
            warnings.append(DataWarning(code="constant_column", severity="info", column=col, message=f"{col}: {msg}"))

        unique_ratio = unique_count / max(non_null_count, 1)
        lower_name = col.lower()
        looks_like_id = (
            non_null_count >= 10
            and unique_ratio >= 0.95
            and (
                lower_name == "id"
                or lower_name.endswith("_id")
                or lower_name.startswith("id_")
                or inferred in ("categorical", "text")
            )
        )
        if looks_like_id:
            msg = "Likely identifier column (nearly all values unique); consider excluding from features."
            col_warnings.append(msg)
            warnings.append(DataWarning(code="possible_identifier", severity="warning", column=col, message=f"{col}: {msg}"))
        elif inferred in ("categorical", "text") and unique_count > 50:
            msg = f"High cardinality ({unique_count} unique values); one-hot encoding may create many sparse columns."
            col_warnings.append(msg)
            warnings.append(DataWarning(code="high_cardinality", severity="warning", column=col, message=f"{col}: {msg}"))

        if missing_pct >= 30.0:
            msg = f"High missingness ({missing_pct:.1f}% missing)."
            col_warnings.append(msg)
            warnings.append(DataWarning(code="high_missingness", severity="warning", column=col, message=f"{col}: {msg}"))

        sample_values = [str(v)[:60] for v in series.dropna().head(5).tolist()]
        numeric_stats: NumericStats | None = None
        top_values: list[ValueCount] = []
        histogram: list[HistogramBin] = []

        if inferred == "numeric":
            num = pd.to_numeric(series, errors="coerce").dropna()
            if len(num) > 0:
                numeric_stats = NumericStats(
                    min=_safe_float(num.min()),
                    p25=_safe_float(num.quantile(0.25)),
                    median=_safe_float(num.median()),
                    mean=_safe_float(num.mean()),
                    p75=_safe_float(num.quantile(0.75)),
                    max=_safe_float(num.max()),
                    std=_safe_float(num.std(ddof=1)) if len(num) > 1 else 0.0,
                )
                histogram = _build_histogram(num)
        else:
            vc = series.dropna().astype(str).value_counts().head(10)
            top_values = [ValueCount(value=str(k)[:60], count=int(v)) for k, v in vc.items()]

        columns.append(
            ColumnProfile(
                name=str(col),
                dtype=str(series.dtype),
                inferred_type=inferred,
                missing_count=missing_count,
                missing_percent=missing_pct,
                unique_count=unique_count,
                non_null_count=non_null_count,
                sample_values=sample_values,
                numeric_stats=numeric_stats,
                top_values=top_values,
                histogram=histogram,
                warnings=col_warnings,
            )
        )

    return DatasetProfile(
        dataset_id=metadata["dataset_id"],
        filename=metadata["filename"],
        extension=metadata["extension"],
        size_bytes=metadata["size_bytes"],
        content_fingerprint=metadata["content_fingerprint"],
        created_at=metadata["created_at"],
        row_count=row_count,
        column_count=col_count,
        memory_bytes=int(df.memory_usage(deep=True).sum()),
        missing_cells=missing_cells,
        missing_percent=round((missing_cells / total_cells) * 100.0, 2),
        duplicate_row_count=duplicate_rows,
        columns=columns,
        warnings=warnings,
    )


def compute_correlation_matrix(df: pd.DataFrame, max_cols: int = 20) -> dict[str, Any]:
    """Compute Pearson correlations across numeric columns for exploratory inspection."""
    num_cols = [c for c in df.columns if infer_column_type(df[c]) == "numeric"][:max_cols]
    if len(num_cols) < 2:
        return {"columns": num_cols, "matrix": [], "strong_pairs": []}

    num_df = df[num_cols].apply(pd.to_numeric, errors="coerce")
    corr = num_df.corr(method="pearson")
    matrix: list[list[float | None]] = []
    strong_pairs: list[dict[str, Any]] = []

    for i, c1 in enumerate(num_cols):
        row: list[float | None] = []
        for j, c2 in enumerate(num_cols):
            v = _safe_float(corr.iat[i, j])
            row.append(round(v, 3) if v is not None else None)
            if j > i and v is not None and abs(v) >= 0.65:
                strong_pairs.append({"col_a": c1, "col_b": c2, "r": round(v, 3)})
        matrix.append(row)

    strong_pairs.sort(key=lambda x: abs(x["r"]), reverse=True)
    return {"columns": num_cols, "matrix": matrix, "strong_pairs": strong_pairs[:12]}
