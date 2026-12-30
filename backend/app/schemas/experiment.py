from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

TaskType = Literal["classification", "regression"]
NumericImputeStrategy = Literal["median", "mean", "most_frequent", "none"]
CategoricalImputeStrategy = Literal["most_frequent", "constant"]
NumericScalingStrategy = Literal["standard", "minmax", "none"]
CategoricalEncodingStrategy = Literal["onehot", "ordinal"]
OutlierStrategy = Literal["none", "clip_iqr"]
EventStatus = Literal["proposed", "applied", "skipped", "failed"]
ExperimentStatus = Literal[
    "CREATED",
    "VALIDATING",
    "PROFILING",
    "READY",
    "RUNNING",
    "SELECTING",
    "FINAL_EVALUATION",
    "COMPLETED",
    "FAILED",
    "CANCELLED",
]


class ColumnPrepOverride(BaseModel):
    numeric_impute: NumericImputeStrategy | None = None
    categorical_impute: CategoricalImputeStrategy | None = None
    numeric_scaling: NumericScalingStrategy | None = None
    categorical_encoding: CategoricalEncodingStrategy | None = None


class PreprocessingOptions(BaseModel):
    numeric_impute: NumericImputeStrategy = "median"
    numeric_scaling: NumericScalingStrategy = "standard"
    categorical_impute: CategoricalImputeStrategy = "most_frequent"
    categorical_constant_fill: str = "missing"
    categorical_encoding: CategoricalEncodingStrategy = "onehot"
    outlier_strategy: OutlierStrategy = "none"
    outlier_iqr_factor: float = Field(default=1.5, ge=1.0, le=5.0)
    drop_duplicates: bool = False
    column_overrides: dict[str, ColumnPrepOverride] = Field(default_factory=dict)


class PreparationPreviewRequest(BaseModel):
    target_column: str | None = None
    included_features: list[str] | None = None
    excluded_features: list[str] = Field(default_factory=list)
    preprocessing_options: PreprocessingOptions = Field(default_factory=PreprocessingOptions)


class PreparationColumnDelta(BaseModel):
    column: str
    role: Literal["feature", "target", "excluded"]
    inferred_type: str
    missing_before: int
    missing_after: int
    steps: list[str]
    status: EventStatus


class PreparationPreviewResponse(BaseModel):
    rows_before: int
    rows_after: int
    duplicates_removed: int
    missing_cells_before: int
    missing_cells_after: int
    included_feature_count: int
    excluded_feature_count: int
    columns: list[PreparationColumnDelta]
    preview_rows_before: list[dict[str, Any]]
    preview_rows_after: list[dict[str, Any]]
    explanation_events: list[dict[str, Any]]


class ExperimentConfig(BaseModel):
    dataset_id: str
    validation_dataset_id: str | None = None
    test_dataset_id: str | None = None
    target_column: str
    task_type: TaskType
    included_features: list[str] | None = None
    excluded_features: list[str] = Field(default_factory=list)
    primary_metric: str
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)
    cv_folds: int = Field(default=5, ge=2, le=10)
    random_seed: int = Field(default=42, ge=0, le=2_147_483_647)
    preprocessing_options: PreprocessingOptions = Field(default_factory=PreprocessingOptions)
    candidate_models: list[str] = Field(default_factory=list)
    compute_budget_seconds: int = Field(default=120, ge=5, le=600)
    tune_best_model: bool = False
    mode: Literal["guided", "custom"] = "guided"


class OperationEvent(BaseModel):
    event_id: str
    experiment_id: str
    sequence: int
    operation_key: str
    title: str
    status: EventStatus
    columns: list[str] = Field(default_factory=list)
    input_summary: dict[str, Any] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)
    reason: str
    explanation_key: str
    rendered_explanation: str = ""
    started_at: str
    duration_ms: float = 0.0
    warnings: list[str] = Field(default_factory=list)


class MetricValue(BaseModel):
    value: float | None = None
    std: float | None = None
    unavailable_reason: str | None = None


class ConfusionMatrixData(BaseModel):
    labels: list[str]
    matrix: list[list[int]]


class CurvePointSeries(BaseModel):
    x: list[float]
    y: list[float]
    score: float | None = None
    label: str = ""


class RegressionDiagnostic(BaseModel):
    actual: list[float]
    predicted: list[float]
    residuals: list[float]


class FeatureImportanceItem(BaseModel):
    feature: str
    importance: float
    method: str


class ModelResult(BaseModel):
    model_key: str
    display_name: str
    is_baseline: bool = False
    status: Literal["completed", "failed", "skipped"]
    selected: bool = False
    validation_metrics: dict[str, MetricValue] = Field(default_factory=dict)
    holdout_metrics: dict[str, MetricValue] = Field(default_factory=dict)
    fit_duration_ms: float = 0.0
    parameters: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    failure_reason: str | None = None


class ArtifactInfo(BaseModel):
    artifact_id: str
    experiment_id: str
    kind: Literal["cleaned_dataset", "pipeline", "manifest", "report"]
    filename: str
    media_type: str
    size_bytes: int
    description: str
    warning: str | None = None
    created_at: str


class ExperimentResponse(BaseModel):
    experiment_id: str
    dataset_id: str
    dataset_filename: str
    dataset_fingerprint: str
    status: ExperimentStatus
    stage_label: str
    current_model: str | None = None
    config: ExperimentConfig
    selected_model_key: str | None = None
    selected_model_name: str | None = None
    primary_metric: str
    validation_strategy: str | None = None
    train_row_count: int | None = None
    holdout_row_count: int | None = None
    dropped_target_missing_rows: int = 0
    dropped_duplicate_rows: int = 0
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None
    elapsed_ms: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None
    models: list[ModelResult] = Field(default_factory=list)
    confusion_matrix: ConfusionMatrixData | None = None
    roc_curve: CurvePointSeries | None = None
    pr_curve: CurvePointSeries | None = None
    regression_diagnostic: RegressionDiagnostic | None = None
    tuning_summary: dict[str, Any] | None = None
    feature_importances: list[FeatureImportanceItem] = Field(default_factory=list)
    artifacts: list[ArtifactInfo] = Field(default_factory=list)
    package_versions: dict[str, str] = Field(default_factory=dict)
    event_count: int = 0
