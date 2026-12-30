from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

from app.schemas.experiment import (
    PreparationColumnDelta,
    PreparationPreviewRequest,
    PreparationPreviewResponse,
    PreprocessingOptions,
)
from app.services.profiling_service import infer_column_type
from app.services.upload_service import serialize_cell


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip numeric columns to IQR bounds learned strictly from training data."""

    def __init__(self, factor: float = 1.5) -> None:
        self.factor = factor

    def fit(self, X: Any, y: Any = None) -> "IQRClipper":
        arr = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(input_features) if input_features is not None else np.arange(len(self.lower_))


class ToStringTransformer(BaseEstimator, TransformerMixin):
    """Coerce categorical/boolean/text arrays cleanly to object strings preserving NaNs."""

    def fit(self, X: Any, y: Any = None) -> "ToStringTransformer":
        return self

    def transform(self, X: Any) -> np.ndarray:
        df = pd.DataFrame(X)
        out = df.where(df.notna(), np.nan).astype(object)
        for col in out.columns:
            mask = out[col].notna()
            out.loc[mask, col] = out.loc[mask, col].astype(str)
        return out.to_numpy(dtype=object)


def classify_feature_columns(
    df: pd.DataFrame, feature_columns: list[str]
) -> tuple[list[str], list[str]]:
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    for col in feature_columns:
        inferred = infer_column_type(df[col])
        if inferred == "numeric":
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
    return numeric_cols, categorical_cols


def resolve_feature_columns(
    all_columns: list[str],
    target_column: str | None,
    included_features: list[str] | None,
    excluded_features: list[str],
) -> tuple[list[str], list[str]]:
    excluded_set = set(excluded_features)
    if included_features is not None:
        included = [c for c in included_features if c in all_columns and c != target_column and c not in excluded_set]
    else:
        included = [c for c in all_columns if c != target_column and c not in excluded_set]
    excluded = [c for c in all_columns if c != target_column and c not in included]
    return included, excluded


def _build_numeric_pipeline(
    impute: str,
    scaling: str,
    outlier_strategy: str,
    iqr_factor: float,
) -> Pipeline:
    steps: list[tuple[str, Any]] = []
    if impute != "none":
        steps.append(("imputer", SimpleImputer(strategy=impute)))
    if outlier_strategy == "clip_iqr":
        steps.append(("clipper", IQRClipper(factor=iqr_factor)))
    if scaling == "standard":
        steps.append(("scaler", StandardScaler()))
    elif scaling == "minmax":
        steps.append(("scaler", MinMaxScaler()))
    return Pipeline(steps=steps or [("identity", "passthrough")])


def _build_categorical_pipeline(
    impute: str,
    constant_fill: str,
    encoding: str,
) -> Pipeline:
    steps: list[tuple[str, Any]] = [("to_str", ToStringTransformer())]
    if impute == "constant":
        steps.append(("imputer", SimpleImputer(strategy="constant", fill_value=constant_fill)))
    else:
        steps.append(("imputer", SimpleImputer(strategy="most_frequent")))
    if encoding == "ordinal":
        steps.append(
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
        )
    else:
        steps.append(
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=50),
            )
        )
    return Pipeline(steps=steps)


def build_preprocessor(
    df: pd.DataFrame,
    feature_columns: list[str],
    options: PreprocessingOptions,
) -> tuple[ColumnTransformer, dict[str, Any]]:
    """Build a leakage-safe ColumnTransformer respecting global and per-column options."""
    numeric_cols, categorical_cols = classify_feature_columns(df, feature_columns)
    transformers: list[tuple[str, Any, list[str]]] = []

    # Group columns by effective pipeline signature so ColumnTransformer stays compact
    num_groups: dict[tuple[str, str], list[str]] = {}
    for col in numeric_cols:
        ov = options.column_overrides.get(col)
        imp = ov.numeric_impute if ov and ov.numeric_impute else options.numeric_impute
        scl = ov.numeric_scaling if ov and ov.numeric_scaling else options.numeric_scaling
        num_groups.setdefault((imp, scl), []).append(col)

    for idx, ((imp, scl), cols) in enumerate(num_groups.items()):
        pipe = _build_numeric_pipeline(imp, scl, options.outlier_strategy, options.outlier_iqr_factor)
        transformers.append((f"num_{idx}", pipe, cols))

    cat_groups: dict[tuple[str, str], list[str]] = {}
    for col in categorical_cols:
        ov = options.column_overrides.get(col)
        imp = ov.categorical_impute if ov and ov.categorical_impute else options.categorical_impute
        enc = ov.categorical_encoding if ov and ov.categorical_encoding else options.categorical_encoding
        cat_groups.setdefault((imp, enc), []).append(col)

    for idx, ((imp, enc), cols) in enumerate(cat_groups.items()):
        pipe = _build_categorical_pipeline(imp, options.categorical_constant_fill, enc)
        transformers.append((f"cat_{idx}", pipe, cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    meta = {
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "numeric_groups": [
            {"columns": cols, "impute": imp, "scaling": scl}
            for (imp, scl), cols in num_groups.items()
        ],
        "categorical_groups": [
            {"columns": cols, "impute": imp, "encoding": enc}
            for (imp, enc), cols in cat_groups.items()
        ],
    }
    return preprocessor, meta


def preview_preparation(
    df: pd.DataFrame,
    req: PreparationPreviewRequest,
) -> PreparationPreviewResponse:
    """Preview proposed preprocessing effects without mutating the stored raw dataset."""
    opts = req.preprocessing_options
    included, excluded = resolve_feature_columns(
        list(df.columns), req.target_column, req.included_features, req.excluded_features
    )

    rows_before = int(len(df))
    working = df.copy()
    duplicates_removed = 0
    if opts.drop_duplicates:
        duplicates_removed = int(working.duplicated().sum())
        working = working.drop_duplicates().reset_index(drop=True)
    rows_after = int(len(working))

    preview_before = [
        {k: serialize_cell(v) for k, v in row.items()}
        for row in df.head(10).to_dict(orient="records")
    ]

    after_df = working.copy()
    deltas: list[PreparationColumnDelta] = []
    events: list[dict[str, Any]] = []
    missing_before_total = 0
    missing_after_total = 0

    for col in df.columns:
        inferred = infer_column_type(df[col])
        m_before = int(df[col].isna().sum())
        m_after = int(after_df[col].isna().sum())
        missing_before_total += m_before

        if col == req.target_column:
            role = "target"
            steps = ["Target column (kept unchanged)"]
            status = "skipped"
        elif col in excluded:
            role = "excluded"
            steps = ["Excluded from modeling features"]
            status = "proposed"
        else:
            role = "feature"
            steps = []
            ov = opts.column_overrides.get(col)
            if inferred == "numeric":
                imp = ov.numeric_impute if ov and ov.numeric_impute else opts.numeric_impute
                scl = ov.numeric_scaling if ov and ov.numeric_scaling else opts.numeric_scaling
                if imp != "none":
                    num_col = pd.to_numeric(after_df[col], errors="coerce")
                    fill_val = (
                        num_col.median()
                        if imp == "median"
                        else num_col.mean()
                        if imp == "mean"
                        else (num_col.mode().iloc[0] if not num_col.mode().empty else np.nan)
                    )
                    if m_after > 0 and not pd.isna(fill_val):
                        after_df[col] = num_col.fillna(fill_val)
                    steps.append(f"Impute ({imp})")
                if opts.outlier_strategy == "clip_iqr":
                    num_col = pd.to_numeric(after_df[col], errors="coerce")
                    if num_col.notna().sum() >= 4:
                        q1, q3 = num_col.quantile(0.25), num_col.quantile(0.75)
                        iqr = q3 - q1
                        after_df[col] = num_col.clip(
                            q1 - opts.outlier_iqr_factor * iqr,
                            q3 + opts.outlier_iqr_factor * iqr,
                        )
                    steps.append(f"Clip outliers (IQR×{opts.outlier_iqr_factor})")
                if scl != "none":
                    steps.append(f"Scale ({scl}) inside CV folds")
            else:
                imp = ov.categorical_impute if ov and ov.categorical_impute else opts.categorical_impute
                enc = ov.categorical_encoding if ov and ov.categorical_encoding else opts.categorical_encoding
                if imp == "constant":
                    after_df[col] = after_df[col].fillna(opts.categorical_constant_fill)
                    steps.append(f"Impute (constant='{opts.categorical_constant_fill}')")
                else:
                    mode_vals = after_df[col].dropna().mode()
                    if m_after > 0 and not mode_vals.empty:
                        after_df[col] = after_df[col].fillna(mode_vals.iloc[0])
                    steps.append("Impute (most_frequent)")
                steps.append(f"Encode ({enc}) inside CV folds")
            m_after = int(after_df[col].isna().sum())
            status = "proposed"

        missing_after_total += m_after
        deltas.append(
            PreparationColumnDelta(
                column=col,
                role=role,
                inferred_type=inferred,
                missing_before=m_before,
                missing_after=m_after,
                steps=steps,
                status=status,
            )
        )

    if opts.drop_duplicates:
        events.append(
            {
                "title": "Duplicate removal (preview)",
                "status": "proposed",
                "detail": f"Would remove {duplicates_removed} exact duplicate row(s) before train/holdout split.",
            }
        )
    else:
        events.append(
            {
                "title": "Duplicate removal",
                "status": "skipped",
                "detail": "Disabled by default so raw rows are preserved.",
            }
        )

    events.append(
        {
            "title": "Leakage-safe pipeline plan",
            "status": "proposed",
            "detail": (
                f"{len(included)} feature(s) selected, {len(excluded)} excluded. "
                f"Imputation, encoding, scaling, and optional outlier clipping are fitted strictly inside each CV training fold during training."
            ),
        }
    )

    preview_cols = [c for c in after_df.columns if c not in excluded]
    preview_after = [
        {k: serialize_cell(v) for k, v in row.items()}
        for row in after_df[preview_cols].head(10).to_dict(orient="records")
    ]

    return PreparationPreviewResponse(
        rows_before=rows_before,
        rows_after=rows_after,
        duplicates_removed=duplicates_removed,
        missing_cells_before=missing_before_total,
        missing_cells_after=missing_after_total,
        included_feature_count=len(included),
        excluded_feature_count=len(excluded),
        columns=deltas,
        preview_rows_before=preview_before,
        preview_rows_after=preview_after,
        explanation_events=events,
    )


def build_exported_cleaned_dataframe(
    df: pd.DataFrame,
    options: PreprocessingOptions,
) -> pd.DataFrame:
    """Apply documented cleaning (optional dedup + imputation) for human-readable CSV export."""
    out = df.copy()
    if options.drop_duplicates:
        out = out.drop_duplicates().reset_index(drop=True)
    for col in out.columns:
        inferred = infer_column_type(out[col])
        ov = options.column_overrides.get(col)
        if inferred == "numeric":
            imp = ov.numeric_impute if ov and ov.numeric_impute else options.numeric_impute
            num_col = pd.to_numeric(out[col], errors="coerce")
            if imp == "median":
                fill_val = num_col.median()
                if not pd.isna(fill_val):
                    out[col] = num_col.fillna(fill_val)
            elif imp == "mean":
                fill_val = num_col.mean()
                if not pd.isna(fill_val):
                    out[col] = num_col.fillna(fill_val)
            elif imp == "most_frequent":
                mode = num_col.mode()
                if not mode.empty:
                    out[col] = num_col.fillna(mode.iloc[0])
        else:
            imp = ov.categorical_impute if ov and ov.categorical_impute else options.categorical_impute
            if imp == "constant":
                out[col] = out[col].fillna(options.categorical_constant_fill)
            else:
                mode = out[col].dropna().mode()
                if not mode.empty:
                    out[col] = out[col].fillna(mode.iloc[0])
    return out
