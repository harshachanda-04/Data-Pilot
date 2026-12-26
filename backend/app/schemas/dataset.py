from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

InferredType = Literal["numeric", "categorical", "boolean", "datetime", "text"]


class NumericStats(BaseModel):
    min: float | None = None
    p25: float | None = None
    median: float | None = None
    mean: float | None = None
    p75: float | None = None
    max: float | None = None
    std: float | None = None


class ValueCount(BaseModel):
    value: str
    count: int


class HistogramBin(BaseModel):
    label: str
    low: float
    high: float
    count: int


class DataWarning(BaseModel):
    code: str
    severity: Literal["info", "warning", "error"] = "warning"
    column: str | None = None
    message: str


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    inferred_type: InferredType
    missing_count: int
    missing_percent: float
    unique_count: int
    non_null_count: int
    sample_values: list[str] = Field(default_factory=list)
    numeric_stats: NumericStats | None = None
    top_values: list[ValueCount] = Field(default_factory=list)
    histogram: list[HistogramBin] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class DatasetProfile(BaseModel):
    dataset_id: str
    filename: str
    extension: str
    size_bytes: int
    content_fingerprint: str
    created_at: str
    row_count: int
    column_count: int
    memory_bytes: int = 0
    missing_cells: int
    missing_percent: float
    duplicate_row_count: int
    columns: list[ColumnProfile]
    warnings: list[DataWarning] = Field(default_factory=list)


class DatasetListItem(BaseModel):
    dataset_id: str
    filename: str
    extension: str
    size_bytes: int
    content_fingerprint: str
    created_at: str
    row_count: int
    column_count: int
    memory_bytes: int = 0
    missing_cells: int
    duplicate_row_count: int


class PreviewResponse(BaseModel):
    dataset_id: str
    columns: list[str]
    rows: list[dict[str, Any]]
    total_rows: int
    offset: int
    limit: int


class TargetCheckRequest(BaseModel):
    target_column: str


class TargetCheckResponse(BaseModel):
    target_column: str
    suggested_task: Literal["classification", "regression"]
    confidence: Literal["high", "medium", "low"]
    needs_confirmation: bool
    reason: str
    recommended_metric: str
    available_metrics: list[dict[str, str]]
    target_missing_count: int
    target_unique_count: int
    class_distribution: list[ValueCount] = Field(default_factory=list)
    warnings: list[DataWarning] = Field(default_factory=list)
    leakage_candidates: list[str] = Field(default_factory=list)
    recommended_cv_folds: int
    can_train: bool
    blocking_reason: str | None = None
