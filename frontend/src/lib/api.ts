import type {
  AutoEdaResponse,
  BackupImportResponse,
  BackupStatusResponse,
  BatchInspectResponse,
  CleaningAnalysisResponse,
  CleaningApplyResponse,
  CleaningOperation,
  CleaningPreviewResponse,
  CleaningUndoResponse,
  BatchPredictResponse,
  CombinePayload,
  CombinePreviewResponse,
  CompatibilityResponse,
  CorrelationResponse,
  DatasetLineageResponse,
  DatasetListItem,
  DatasetProfile,
  ExperimentConfig,
  ExperimentResponse,
  HealthResponse,
  ModelCatalogItem,
  ModelStage,
  NotebookResponse,
  OperationEvent,
  PredictResponse,
  PredictionHistoryItem,
  PreparationPreviewResponse,
  PreprocessingOptions,
  PreviewResponse,
  RegistryFamily,
  TargetCheckResponse,
  TaskType,
} from '../types/api'

export class ApiError extends Error {
  code: string
  hint?: string
  status: number

  constructor(message: string, code: string, status: number, hint?: string) {
    super(message)
    this.code = code
    this.status = status
    this.hint = hint
  }
}

export const API_BASE = (import.meta.env.VITE_API_BASE || '').replace(/\/$/, '')

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init)
  if (!res.ok) {
    let message = `Request failed (${res.status})`
    let code = 'request_failed'
    let hint: string | undefined
    try {
      const body = await res.json()
      if (body?.error) {
        message = body.error.message || message
        code = body.error.code || code
        hint = body.error.hint
      }
    } catch {
      // keep fallback message
    }
    throw new ApiError(message, code, res.status, hint)
  }
  return res.json() as Promise<T>
}

export const api = {
  health: () => request<HealthResponse>('/health'),

  listDatasets: () => request<DatasetListItem[]>('/api/v1/datasets'),

  uploadDataset: (file: File, onProgress?: (pct: number) => void) =>
    new Promise<DatasetProfile>((resolve, reject) => {
      const xhr = new XMLHttpRequest()
      xhr.open('POST', `${API_BASE}/api/v1/datasets`)
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && onProgress) {
          onProgress(Math.round((ev.loaded / ev.total) * 100))
        }
      }
      xhr.onload = () => {
        try {
          const body = JSON.parse(xhr.responseText || '{}')
          if (xhr.status >= 200 && xhr.status < 300) {
            resolve(body as DatasetProfile)
          } else {
            reject(
              new ApiError(
                body?.error?.message || `Upload failed (${xhr.status})`,
                body?.error?.code || 'upload_failed',
                xhr.status,
                body?.error?.hint,
              ),
            )
          }
        } catch {
          reject(new ApiError(`Upload failed (${xhr.status})`, 'upload_failed', xhr.status))
        }
      }
      xhr.onerror = () =>
        reject(new ApiError('Network error while uploading file.', 'network_error', 0))
      const form = new FormData()
      form.append('file', file)
      xhr.send(form)
    }),

  loadSample: (sample: 'classification' | 'regression') =>
    request<DatasetProfile>(`/api/v1/datasets/sample/${sample}`, { method: 'POST' }),

  getDataset: (id: string) => request<DatasetProfile>(`/api/v1/datasets/${id}`),

  getPreview: (id: string, offset = 0, limit = 25) =>
    request<PreviewResponse>(`/api/v1/datasets/${id}/preview?offset=${offset}&limit=${limit}`),

  getCorrelations: (id: string) =>
    request<CorrelationResponse>(`/api/v1/datasets/${id}/correlations`),

  getDatasetEda: (id: string) =>
    request<AutoEdaResponse>(`/api/v1/datasets/${id}/eda`),

  analyzeCleaning: (id: string) =>
    request<CleaningAnalysisResponse>(`/api/v1/datasets/${id}/cleaning/analyze`),

  previewCleaning: (id: string, operations: CleaningOperation[]) =>
    request<CleaningPreviewResponse>(`/api/v1/datasets/${id}/cleaning/preview`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ operations }),
    }),

  applyCleaning: (id: string, operations: CleaningOperation[]) =>
    request<CleaningApplyResponse>(`/api/v1/datasets/${id}/cleaning/apply`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ operations }),
    }),

  undoCleaning: (id: string) =>
    request<CleaningUndoResponse>(`/api/v1/datasets/${id}/cleaning/undo`, { method: 'POST' }),

  datasetDownloadUrl: (id: string) => `${API_BASE}/api/v1/datasets/${id}/download`,

  modelDownloadUrl: (expId: string) => `${API_BASE}/api/v1/experiments/${expId}/model/download`,

  getBackupStatus: () => request<BackupStatusResponse>('/api/v1/backup/status'),

  backupExportUrl: () => `${API_BASE}/api/v1/backup/export`,

  importBackup: (file: File, overwrite = true) => {
    const form = new FormData()
    form.append('file', file)
    form.append('overwrite', String(overwrite))
    return request<BackupImportResponse>('/api/v1/backup/import', { method: 'POST', body: form })
  },

  deleteDataset: (id: string) =>
    request<{ deleted: boolean }>(`/api/v1/datasets/${id}`, { method: 'DELETE' }),

  checkCompatibility: (datasetIds: string[]) =>
    request<CompatibilityResponse>('/api/v1/datasets/compatibility', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dataset_ids: datasetIds }),
    }),

  previewCombine: (payload: CombinePayload) =>
    request<CombinePreviewResponse>('/api/v1/datasets/combine/preview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  combineDatasets: (payload: CombinePayload) =>
    request<DatasetProfile>('/api/v1/datasets/combine', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getDatasetLineage: (id: string) =>
    request<DatasetLineageResponse>(`/api/v1/datasets/${id}/lineage`),

  inspectBatch: (expId: string, file: File) => {
    const form = new FormData()
    form.append('file', file)
    return request<BatchInspectResponse>(`/api/v1/experiments/${expId}/predict/batch/inspect`, {
      method: 'POST',
      body: form,
    })
  },

  runBatchPredict: (
    expId: string,
    file: File,
    columnMapping: Record<string, string>,
    idColumn?: string,
  ) => {
    const form = new FormData()
    form.append('file', file)
    form.append('column_mapping', JSON.stringify(columnMapping))
    if (idColumn) form.append('id_column', idColumn)
    return request<BatchPredictResponse>(`/api/v1/experiments/${expId}/predict/batch`, {
      method: 'POST',
      body: form,
    })
  },

  getPredictionHistory: () =>
    request<PredictionHistoryItem[]>('/api/v1/predictions/history'),

  listRegistry: () => request<RegistryFamily[]>('/api/v1/registry/models'),

  registerModel: (payload: { name: string; experiment_id: string; notes?: string }) =>
    request<RegistryFamily>('/api/v1/registry/models', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  updateModelStage: (modelId: string, version: number, stage: ModelStage) =>
    request<RegistryFamily>(`/api/v1/registry/models/${modelId}/versions/${version}/stage`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ stage }),
    }),

  deleteRegisteredModel: (modelId: string) =>
    request<{ deleted: boolean }>(`/api/v1/registry/models/${modelId}`, { method: 'DELETE' }),

  checkTarget: (id: string, target_column: string) =>
    request<TargetCheckResponse>(`/api/v1/datasets/${id}/target-check`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ target_column }),
    }),

  preparationPreview: (
    id: string,
    payload: {
      target_column: string | null
      included_features: string[] | null
      excluded_features: string[]
      preprocessing_options: PreprocessingOptions
    },
  ) =>
    request<PreparationPreviewResponse>(`/api/v1/datasets/${id}/preparation-preview`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  listModels: (taskType?: TaskType, includeUnavailable = false) => {
    const params = new URLSearchParams()
    if (taskType) params.set('task_type', taskType)
    if (includeUnavailable) params.set('include_unavailable', 'true')
    const qs = params.toString()
    return request<ModelCatalogItem[]>(`/api/v1/models${qs ? `?${qs}` : ''}`)
  },

  createExperiment: (config: ExperimentConfig) =>
    request<ExperimentResponse>('/api/v1/experiments', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    }),

  listExperiments: (datasetId?: string) =>
    request<ExperimentResponse[]>(
      datasetId ? `/api/v1/experiments?dataset_id=${datasetId}` : '/api/v1/experiments',
    ),

  getExperiment: (id: string) => request<ExperimentResponse>(`/api/v1/experiments/${id}`),

  cancelExperiment: (id: string) =>
    request<ExperimentResponse>(`/api/v1/experiments/${id}/cancel`, { method: 'POST' }),

  deleteExperiment: (id: string) =>
    request<{ deleted: boolean }>(`/api/v1/experiments/${id}`, { method: 'DELETE' }),

  predictRow: (id: string, row: Record<string, unknown>) =>
    request<PredictResponse>(`/api/v1/experiments/${id}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ row }),
    }),

  getExperimentEvents: (id: string) =>
    request<OperationEvent[]>(`/api/v1/experiments/${id}/events`),

  getNotebook: (id: string) =>
    request<NotebookResponse>(`/api/v1/experiments/${id}/notebook`),

  notebookDownloadUrl: (id: string) => `${API_BASE}/api/v1/experiments/${id}/notebook/download`,

  downloadUrl: (artifactId: string) => `${API_BASE}/api/v1/artifacts/${artifactId}/download`,

  dashboardUrl: (expId: string) => `${API_BASE}/api/v1/experiments/${expId}/dashboard`,

  resolveUrl: (path: string) => (path.startsWith('http') ? path : `${API_BASE}${path}`),
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export function formatMetric(val: number | null | undefined, digits = 4): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  return Math.abs(val) >= 100 ? val.toLocaleString(undefined, { maximumFractionDigits: 1 }) : val.toFixed(digits)
}

export function formatRelativeDate(iso: string): string {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export const DEFAULT_PREPROCESSING: PreprocessingOptions = {
  numeric_impute: 'median',
  numeric_scaling: 'standard',
  categorical_impute: 'most_frequent',
  categorical_constant_fill: 'missing',
  categorical_encoding: 'onehot',
  outlier_strategy: 'none',
  outlier_iqr_factor: 1.5,
  drop_duplicates: false,
  column_overrides: {},
}
