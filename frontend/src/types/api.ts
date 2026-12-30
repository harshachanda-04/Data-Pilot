export type InferredType = 'numeric' | 'categorical' | 'boolean' | 'datetime' | 'text'
export type TaskType = 'classification' | 'regression'
export type EventStatus = 'proposed' | 'applied' | 'skipped' | 'failed'
export type ExperimentStatus =
  | 'CREATED'
  | 'VALIDATING'
  | 'PROFILING'
  | 'READY'
  | 'RUNNING'
  | 'SELECTING'
  | 'FINAL_EVALUATION'
  | 'COMPLETED'
  | 'FAILED'
  | 'CANCELLED'

export interface HealthResponse {
  status: string
  service: string
  limits: {
    max_upload_mb: number
    max_rows: number
    max_cols: number
    default_budget_seconds: number
  }
  storage_mode?: 'local' | 'ephemeral'
  persistent?: boolean
}

export interface BackupStatusResponse {
  storage_mode: 'local' | 'ephemeral'
  persistent: boolean
  counts: {
    datasets: number
    experiments: number
    registry_models: number
    prediction_history: number
  }
  note: string
}

export interface BackupImportResponse {
  restored: boolean
  restored_files: number
  skipped_files: number
  overwrite: boolean
  workspace_counts: BackupStatusResponse['counts']
  manifest_created_at: string | null
}

export interface AutoEdaResponse {
  row_count: number
  column_count: number
  numeric_count: number
  categorical_count: number
  quality_score: {
    overall: number
    grade: string
    breakdown: { label: string; weight: number; score: number }[]
    deductions: string[]
  }
  missing_analysis: {
    total_missing: number
    missing_pct: number
    columns: { column: string; missing_count: number; missing_pct: number }[]
    matrix: { columns: string[]; row_indices: number[]; matrix: number[][] } | null
  }
  distributions: {
    column: string
    count: number
    mean: number | null
    median: number | null
    std: number | null
    min: number | null
    max: number | null
    iqr: number | null
    cv: number | null
    zeros_count: number
    skewness: number | null
    skew_label: string
    kurtosis: number | null
    normality_test: string
    normality_p: number | null
    looks_normal: boolean | null
  }[]
  outliers: {
    column: string
    iqr_count: number
    iqr_pct: number
    zscore_count: number
    zscore_pct: number
    lower_bound: number | null
    upper_bound: number | null
    sample_values: (number | null)[]
  }[]
  correlations: {
    pearson: CorrelationResponse & { method: string }
    spearman: CorrelationResponse & { method: string }
  }
  recommendations: {
    id: string
    kind: 'scatter' | 'histogram' | 'bar' | 'box'
    title: string
    reason: string
    x: (string | number | null)[]
    y: (number | null)[]
    x_label: string
    y_label: string
  }[]
}

export interface CleaningOperation {
  kind: 'drop_duplicates' | 'convert_type' | 'fill_missing' | 'normalize_categories'
  column?: string
  target_type?: 'numeric' | 'datetime'
  strategy?: 'median' | 'mean' | 'mode' | 'constant' | 'drop_rows' | 'drop_column'
  fill_value?: string
  mapping?: Record<string, string>
}

export interface CleaningAnalysisResponse {
  row_count: number
  column_count: number
  duplicates: { count: number; sample_rows: Record<string, unknown>[] }
  wrong_types: {
    column: string
    current_type: string
    suggested_type: 'numeric' | 'datetime'
    confidence: number
    sample_values: string[]
    reason: string
  }[]
  missing_recommendations: {
    column: string
    inferred_type: string
    missing_count: number
    missing_pct: number
    recommended_strategy: 'median' | 'mean' | 'mode' | 'constant' | 'drop_column'
    reason: string
  }[]
  inconsistent_categories: {
    column: string
    mapping: Record<string, string>
    affected_rows: number
    variants_found: number
    examples: string[]
  }[]
  undo_steps_available: number
  history: { step_id: string; summary: string; applied_at: string }[]
}

export interface CleaningPreviewResponse {
  rows_before: number
  rows_after: number
  columns_before: number
  columns_after: number
  missing_before: number
  missing_after: number
  duplicates_before: number
  duplicates_after: number
  changes: string[]
  before_columns: string[]
  after_columns: string[]
  before_rows: Record<string, unknown>[]
  after_rows: Record<string, unknown>[]
}

export interface CleaningApplyResponse {
  applied: boolean
  changes: string[]
  undo_steps_available: number
  profile: DatasetProfile
}

export interface CleaningUndoResponse {
  undone: boolean
  reverted_step: string
  undo_steps_available: number
  profile: DatasetProfile
}

export interface NumericStats {
  min: number | null
  p25: number | null
  median: number | null
  mean: number | null
  p75: number | null
  max: number | null
  std: number | null
}

export interface ValueCount {
  value: string
  count: number
}

export interface HistogramBin {
  label: string
  low: number
  high: number
  count: number
}

export interface DataWarning {
  code: string
  severity: 'info' | 'warning' | 'error'
  column?: string | null
  message: string
}

export interface ColumnProfile {
  name: string
  dtype: string
  inferred_type: InferredType
  missing_count: number
  missing_percent: number
  unique_count: number
  non_null_count: number
  sample_values: string[]
  numeric_stats: NumericStats | null
  top_values: ValueCount[]
  histogram: HistogramBin[]
  warnings: string[]
}

export interface DatasetProfile {
  dataset_id: string
  filename: string
  extension: string
  size_bytes: number
  content_fingerprint: string
  created_at: string
  row_count: number
  column_count: number
  memory_bytes: number
  missing_cells: number
  missing_percent: number
  duplicate_row_count: number
  columns: ColumnProfile[]
  warnings: DataWarning[]
}

export interface DatasetListItem {
  dataset_id: string
  filename: string
  extension: string
  size_bytes: number
  content_fingerprint: string
  created_at: string
  row_count: number
  column_count: number
  memory_bytes: number
  missing_cells: number
  duplicate_row_count: number
}

export interface PreviewResponse {
  dataset_id: string
  columns: string[]
  rows: Record<string, unknown>[]
  total_rows: number
  offset: number
  limit: number
}

export interface CorrelationResponse {
  columns: string[]
  matrix: (number | null)[][]
  strong_pairs: { col_a: string; col_b: string; r: number }[]
}

export interface PredictResponse {
  experiment_id: string
  task_type: TaskType
  target_column: string
  prediction: string | number
  probabilities: { label: string; probability: number }[]
  selected_model_name: string | null
}

export interface NotebookCell {
  cell_type: 'markdown' | 'code'
  source: string[]
}

export interface NotebookResponse {
  experiment_id: string
  filename: string
  dataset_filename: string
  target_column: string
  selected_model_name: string | null
  notebook: {
    nbformat: number
    nbformat_minor: number
    cells: NotebookCell[]
  }
}

export interface CompatibilityResponse {
  dataset_count: number
  common_columns: string[]
  all_columns: string[]
  schema_overlap_pct: number
  candidate_keys: {
    column: string
    overlap_pct: number
    unique_ratio: number
    looks_like_key: boolean
  }[]
  recommended_mode: 'concat' | 'merge'
  summary: string
}

export interface RelationshipStats {
  mode: 'concat' | 'merge'
  input_rows: number[]
  unmatched_left: number
  unmatched_right: number
  duplicate_left_keys: number
  duplicate_right_keys: number
  row_multiplication_ratio: number
  output_rows: number
  output_columns: number
}

export interface CombinePayload {
  dataset_ids: string[]
  output_name: string
  mode: 'concat' | 'merge'
  align: 'union' | 'intersection'
  add_source_column: boolean
  join_key?: string | null
  join_type: 'inner' | 'left' | 'right' | 'full'
}

export interface CombinePreviewResponse {
  columns: string[]
  rows: Record<string, unknown>[]
  relationship_stats: RelationshipStats
}

export interface DatasetLineageResponse {
  dataset_id: string
  filename: string
  lineage_operation: string
  combine_spec: Record<string, unknown> | null
  relationship_stats: RelationshipStats | null
  parents: { dataset_id: string; filename: string; row_count: number }[]
  children: { dataset_id: string; filename: string; row_count: number }[]
}

export interface BatchInspectResponse {
  row_count: number
  expected_features: string[]
  incoming_columns: string[]
  matched_columns: string[]
  missing_columns: string[]
  extra_columns: string[]
  ready: boolean
}

export interface BatchPredictResponse {
  job_id: string
  experiment_id: string
  filename: string
  row_count: number
  prediction_column: string
  summary: Record<string, unknown>
  columns: string[]
  preview_rows: Record<string, unknown>[]
  download_url: string
}

export interface PredictionHistoryItem {
  id: string
  mode: 'manual' | 'batch'
  experiment_id: string
  model_name: string | null
  target_column: string
  task_type: TaskType
  row_count: number
  summary: string
  download_url?: string
  created_at: string
}

export type ModelStage = 'candidate' | 'staging' | 'production' | 'archived'

export interface RegistryVersion {
  version: number
  experiment_id: string
  algorithm: string | null
  primary_metric: string
  cv_score: number | null
  holdout_score: number | null
  dataset_filename: string
  dataset_fingerprint: string
  stage: ModelStage
  notes: string
  pipeline_artifact_id: string | null
  created_at: string
}

export interface RegistryFamily {
  model_id: string
  name: string
  task_type: TaskType
  target_column: string
  created_at: string
  versions: RegistryVersion[]
}

export interface MetricOption {
  key: string
  label: string
  description: string
}

export interface TargetCheckResponse {
  target_column: string
  suggested_task: TaskType
  confidence: 'high' | 'medium' | 'low'
  needs_confirmation: boolean
  reason: string
  recommended_metric: string
  available_metrics: MetricOption[]
  target_missing_count: number
  target_unique_count: number
  class_distribution: ValueCount[]
  warnings: DataWarning[]
  leakage_candidates: string[]
  recommended_cv_folds: number
  can_train: boolean
  blocking_reason: string | null
}

export interface ColumnPrepOverride {
  numeric_impute?: 'median' | 'mean' | 'most_frequent' | 'none' | null
  categorical_impute?: 'most_frequent' | 'constant' | null
  numeric_scaling?: 'standard' | 'minmax' | 'none' | null
  categorical_encoding?: 'onehot' | 'ordinal' | null
}

export interface PreprocessingOptions {
  numeric_impute: 'median' | 'mean' | 'most_frequent' | 'none'
  numeric_scaling: 'standard' | 'minmax' | 'none'
  categorical_impute: 'most_frequent' | 'constant'
  categorical_constant_fill: string
  categorical_encoding: 'onehot' | 'ordinal'
  outlier_strategy: 'none' | 'clip_iqr'
  outlier_iqr_factor: number
  drop_duplicates: boolean
  column_overrides: Record<string, ColumnPrepOverride>
}

export interface PreparationColumnDelta {
  column: string
  role: 'feature' | 'target' | 'excluded'
  inferred_type: string
  missing_before: number
  missing_after: number
  steps: string[]
  status: EventStatus
}

export interface PreparationPreviewResponse {
  rows_before: number
  rows_after: number
  duplicates_removed: number
  missing_cells_before: number
  missing_cells_after: number
  included_feature_count: number
  excluded_feature_count: number
  columns: PreparationColumnDelta[]
  preview_rows_before: Record<string, unknown>[]
  preview_rows_after: Record<string, unknown>[]
  explanation_events: { title: string; status: EventStatus; detail: string }[]
}

export interface ModelCatalogItem {
  key: string
  display_name: string
  task_type: TaskType
  description: string
  is_baseline: boolean
  family?: string
  speed?: 'fast' | 'medium' | 'heavy'
  available?: boolean
  requires_package?: string | null
}

export interface ExperimentConfig {
  dataset_id: string
  validation_dataset_id?: string | null
  test_dataset_id?: string | null
  target_column: string
  task_type: TaskType
  included_features: string[] | null
  excluded_features: string[]
  primary_metric: string
  test_size: number
  cv_folds: number
  random_seed: number
  preprocessing_options: PreprocessingOptions
  candidate_models: string[]
  compute_budget_seconds: number
  tune_best_model?: boolean
  mode: 'guided' | 'custom'
}

export interface MetricValue {
  value: number | null
  std: number | null
  unavailable_reason: string | null
}

export interface ModelResult {
  model_key: string
  display_name: string
  is_baseline: boolean
  status: 'completed' | 'failed' | 'skipped'
  selected: boolean
  validation_metrics: Record<string, MetricValue>
  holdout_metrics: Record<string, MetricValue>
  fit_duration_ms: number
  parameters: Record<string, unknown>
  warnings: string[]
  failure_reason: string | null
}

export interface ConfusionMatrixData {
  labels: string[]
  matrix: number[][]
}

export interface CurvePointSeries {
  x: number[]
  y: number[]
  score: number | null
  label: string
}

export interface TuningSummary {
  model_name: string
  metric: string
  before_cv: number | null
  tuned_cv: number | null
  improved: boolean
  best_params: Record<string, unknown>
  iterations: number
}

export interface RegressionDiagnostic {
  actual: number[]
  predicted: number[]
  residuals: number[]
}

export interface FeatureImportanceItem {
  feature: string
  importance: number
  method: string
}

export interface ArtifactInfo {
  artifact_id: string
  experiment_id: string
  kind: 'cleaned_dataset' | 'pipeline' | 'manifest' | 'report'
  filename: string
  media_type: string
  size_bytes: number
  description: string
  warning: string | null
  created_at: string
}

export interface OperationEvent {
  event_id: string
  experiment_id: string
  sequence: number
  operation_key: string
  title: string
  status: EventStatus
  columns: string[]
  input_summary: Record<string, unknown>
  parameters: Record<string, unknown>
  output_summary: Record<string, unknown>
  reason: string
  explanation_key: string
  rendered_explanation: string
  started_at: string
  duration_ms: number
  warnings: string[]
}

export interface ExperimentResponse {
  experiment_id: string
  dataset_id: string
  dataset_filename: string
  dataset_fingerprint: string
  status: ExperimentStatus
  stage_label: string
  current_model: string | null
  config: ExperimentConfig
  selected_model_key: string | null
  selected_model_name: string | null
  primary_metric: string
  validation_strategy: string | null
  train_row_count: number | null
  holdout_row_count: number | null
  dropped_target_missing_rows: number
  dropped_duplicate_rows: number
  created_at: string
  started_at: string | null
  completed_at: string | null
  elapsed_ms: number
  warnings: string[]
  error_message: string | null
  models: ModelResult[]
  confusion_matrix: ConfusionMatrixData | null
  roc_curve?: CurvePointSeries | null
  pr_curve?: CurvePointSeries | null
  regression_diagnostic: RegressionDiagnostic | null
  tuning_summary?: TuningSummary | null
  feature_importances: FeatureImportanceItem[]
  artifacts: ArtifactInfo[]
  package_versions: Record<string, string>
  event_count: number
}
