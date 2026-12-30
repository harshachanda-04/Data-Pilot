import React, { useEffect, useState } from 'react'
import { AlertTriangle, Play, Sliders, Sparkles } from 'lucide-react'
import { AlertBox, Badge, Button, Panel, SectionHeader } from '../../components/ui'
import { api, ApiError } from '../../lib/api'
import type {
  DatasetListItem,
  DatasetProfile,
  ExperimentConfig,
  ExperimentResponse,
  ModelCatalogItem,
  PreprocessingOptions,
  TargetCheckResponse,
  TaskType,
} from '../../types/api'

interface ExperimentSetupViewProps {
  profile: DatasetProfile
  allDatasets?: DatasetListItem[]
  targetColumn: string
  excludedFeatures: string[]
  preprocessingOptions: PreprocessingOptions
  onChangeTarget: (col: string) => void
  onChangeExcluded: (cols: string[]) => void
  onChangePreprocessing: (opts: PreprocessingOptions) => void
  onExperimentStarted: (exp: ExperimentResponse) => void
}

const CLASSIFICATION_METRICS = [
  { key: 'f1', label: 'F1 Score' },
  { key: 'accuracy', label: 'Accuracy' },
  { key: 'balanced_accuracy', label: 'Balanced Accuracy' },
  { key: 'roc_auc', label: 'ROC-AUC' },
  { key: 'precision', label: 'Precision' },
  { key: 'recall', label: 'Recall' },
]

const REGRESSION_METRICS = [
  { key: 'rmse', label: 'RMSE' },
  { key: 'mae', label: 'MAE' },
  { key: 'r2', label: 'R²' },
  { key: 'mape', label: 'MAPE' },
]

export const ExperimentSetupView: React.FC<ExperimentSetupViewProps> = ({
  profile,
  allDatasets = [],
  targetColumn,
  excludedFeatures,
  preprocessingOptions,
  onChangeTarget,
  onChangeExcluded,
  onChangePreprocessing,
  onExperimentStarted,
}) => {
  const [mode, setMode] = useState<'guided' | 'single' | 'custom'>('guided')
  const [singleModel, setSingleModel] = useState('')
  const [valDatasetId, setValDatasetId] = useState('')
  const [testDatasetId, setTestDatasetId] = useState('')
  const [targetCheck, setTargetCheck] = useState<TargetCheckResponse | null>(null)
  const [checking, setChecking] = useState(false)
  const [taskType, setTaskType] = useState<TaskType>('classification')
  const [primaryMetric, setPrimaryMetric] = useState('f1')
  const [testSize, setTestSize] = useState(0.2)
  const [cvFolds, setCvFolds] = useState(5)
  const [randomSeed, setRandomSeed] = useState(42)
  const [budgetSeconds, setBudgetSeconds] = useState(120)
  const [tuneBestModel, setTuneBestModel] = useState(false)
  const [modelsCatalog, setModelsCatalog] = useState<ModelCatalogItem[]>([])
  const [selectedModels, setSelectedModels] = useState<string[]>([])
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<{ message: string; hint?: string } | null>(null)

  useEffect(() => {
    if (!targetColumn) {
      setTargetCheck(null)
      return
    }
    let active = true
    setChecking(true)
    setError(null)
    api
      .checkTarget(profile.dataset_id, targetColumn)
      .then((res) => {
        if (!active) return
        setTargetCheck(res)
        setTaskType(res.suggested_task)
        setPrimaryMetric(res.recommended_metric)
        setCvFolds(res.recommended_cv_folds)
      })
      .catch((err) => {
        if (active) setError({ message: err instanceof Error ? err.message : 'Failed to inspect target.' })
      })
      .finally(() => {
        if (active) setChecking(false)
      })
    return () => {
      active = false
    }
  }, [profile.dataset_id, targetColumn])

  useEffect(() => {
    let active = true
    api.listModels(taskType, false).then((items) => {
      if (!active) return
      const runnable = items.filter((m) => m.available !== false)
      setModelsCatalog(runnable)
      const keys = runnable.map((m) => m.key)
      setSelectedModels(keys)
      setSingleModel((prev) => {
        if (keys.includes(prev)) return prev
        const preferred = runnable.find((m) => !m.is_baseline) ?? runnable[0]
        return preferred?.key ?? ''
      })
    })
    const validKeys = (taskType === 'classification' ? CLASSIFICATION_METRICS : REGRESSION_METRICS).map(
      (m) => m.key,
    )
    if (!validKeys.includes(primaryMetric)) {
      setPrimaryMetric(taskType === 'classification' ? 'f1' : 'rmse')
    }
    return () => {
      active = false
    }
  }, [taskType])

  const includedCount = profile.columns.filter(
    (c) => c.name !== targetColumn && !excludedFeatures.includes(c.name),
  ).length

  const likelyIds = profile.columns.filter(
    (c) => c.name !== targetColumn && c.warnings.some((w) => w.toLowerCase().includes('identifier')),
  )
  const metricsList = taskType === 'classification' ? CLASSIFICATION_METRICS : REGRESSION_METRICS

  async function handleStart() {
    if (!targetColumn) {
      setError({ message: 'Please explicitly select a target column before starting.' })
      return
    }
    if (includedCount === 0) {
      setError({ message: 'At least one feature column must be included.' })
      return
    }
    if (targetCheck && !targetCheck.can_train) {
      setError({ message: targetCheck.blocking_reason || 'Target cannot be used for training.' })
      return
    }
    setSubmitting(true)
    setError(null)
    const config: ExperimentConfig = {
      dataset_id: profile.dataset_id,
      validation_dataset_id: valDatasetId || null,
      test_dataset_id: testDatasetId || null,
      target_column: targetColumn,
      task_type: taskType,
      included_features: null,
      excluded_features: excludedFeatures.filter((c) => c !== targetColumn),
      primary_metric: primaryMetric,
      test_size: testSize,
      cv_folds: cvFolds,
      random_seed: randomSeed,
      preprocessing_options: preprocessingOptions,
      candidate_models:
        mode === 'single' ? (singleModel ? [singleModel] : []) : mode === 'custom' ? selectedModels : [],
      compute_budget_seconds: budgetSeconds,
      tune_best_model: tuneBestModel,
      mode: mode === 'guided' ? 'guided' : 'custom',
    }
    try {
      const started = await api.createExperiment(config)
      onExperimentStarted(started)
    } catch (err) {
      if (err instanceof ApiError) {
        setError({ message: err.message, hint: err.hint })
      } else {
        setError({ message: 'Could not start experiment.' })
      }
    } finally {
      setSubmitting(false)
    }
  }

  function excludeSuggested(cols: string[]) {
    const next = Array.from(new Set([...excludedFeatures, ...cols.filter((c) => c !== targetColumn)]))
    onChangeExcluded(next)
  }

  return (
    <div className="space-y-5">
      <SectionHeader
        title="Configure experiment"
        subtitle="Explicitly confirm target, task type, validation strategy, and metric before training."
        action={
          <div
            className="inline-flex rounded-md border p-0.5 text-[12.5px]"
            style={{ borderColor: 'var(--border)', backgroundColor: 'var(--surface-subtle)' }}
          >
            <button
              onClick={() => setMode('guided')}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded font-medium cursor-pointer"
              style={{
                backgroundColor: mode === 'guided' ? 'var(--surface)' : 'transparent',
                color: mode === 'guided' ? 'var(--text)' : 'var(--text-muted)',
              }}
            >
              <Sparkles size={14} /> Automatic
            </button>
            <button
              onClick={() => setMode('single')}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded font-medium cursor-pointer"
              style={{
                backgroundColor: mode === 'single' ? 'var(--surface)' : 'transparent',
                color: mode === 'single' ? 'var(--text)' : 'var(--text-muted)',
              }}
            >
              Single model
            </button>
            <button
              onClick={() => setMode('custom')}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded font-medium cursor-pointer"
              style={{
                backgroundColor: mode === 'custom' ? 'var(--surface)' : 'transparent',
                color: mode === 'custom' ? 'var(--text)' : 'var(--text-muted)',
              }}
            >
              <Sliders size={14} /> Custom
            </button>
          </div>
        }
      />

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <div className="xl:col-span-8 space-y-4">
          {/* Step 1: Target selection */}
          <Panel className="p-5 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>
                1. Target column (required)
              </h3>
              <Badge tone={targetColumn ? 'success' : 'warning'}>
                {targetColumn ? 'selected' : 'awaiting selection'}
              </Badge>
            </div>
            <p className="text-[12.5px]" style={{ color: 'var(--text-secondary)' }}>
              DataPilot AI never guesses your target column automatically. Choose the column you want to predict.
            </p>
            <select
              value={targetColumn}
              onChange={(e) => onChangeTarget(e.target.value)}
              aria-label="Target column"
              className="w-full max-w-md rounded-md border px-3 py-2 text-[13.5px] font-mono-code"
              style={{
                backgroundColor: 'var(--surface-subtle)',
                borderColor: targetColumn ? 'var(--accent-border)' : 'var(--border-strong)',
                color: 'var(--text)',
              }}
            >
              <option value="">— Select target column —</option>
              {profile.columns.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name} ({c.inferred_type}, {c.unique_count} unique)
                </option>
              ))}
            </select>

            {checking && (
              <div className="text-[12.5px]" style={{ color: 'var(--text-muted)' }}>
                Inspecting target values and leakage risks…
              </div>
            )}

            {targetCheck && (
              <div className="space-y-3 pt-1">
                <div className="flex flex-wrap items-center gap-2 text-[13px]">
                  <span style={{ color: 'var(--text-secondary)' }}>Suggested task:</span>
                  <Badge tone="accent">{targetCheck.suggested_task}</Badge>
                  <Badge tone={targetCheck.confidence === 'high' ? 'success' : 'warning'}>
                    {targetCheck.confidence} confidence
                  </Badge>
                  <span className="text-[12.5px]" style={{ color: 'var(--text-muted)' }}>
                    {targetCheck.reason}
                  </span>
                </div>

                {!targetCheck.can_train && targetCheck.blocking_reason && (
                  <AlertBox tone="error" title="Target cannot be trained">
                    {targetCheck.blocking_reason}
                  </AlertBox>
                )}

                {targetCheck.warnings.map((w, idx) => (
                  <AlertBox
                    key={idx}
                    tone={w.severity === 'error' ? 'error' : w.severity === 'warning' ? 'warning' : 'info'}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span>{w.message}</span>
                      {w.code === 'potential_leakage' && w.column && !excludedFeatures.includes(w.column) && (
                        <Button size="sm" onClick={() => excludeSuggested([w.column!])}>
                          Exclude {w.column}
                        </Button>
                      )}
                    </div>
                  </AlertBox>
                ))}
              </div>
            )}

            {likelyIds.length > 0 && (
              <AlertBox tone="info">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span>
                    Advisory: likely identifier column(s) detected (
                    <span className="font-mono-code">{likelyIds.map((c) => c.name).join(', ')}</span>).
                    Excluding IDs helps prevent overfitting.
                  </span>
                  {likelyIds.some((c) => !excludedFeatures.includes(c.name)) && (
                    <Button size="sm" onClick={() => excludeSuggested(likelyIds.map((c) => c.name))}>
                      Exclude ID column(s)
                    </Button>
                  )}
                </div>
              </AlertBox>
            )}
          </Panel>

          {/* Step 2: Task & metric */}
          <Panel className="p-5 space-y-4">
            <h3 className="text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>
              2. Confirm task & primary metric
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <label className="block text-[12.5px]">
                <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>
                  Task type
                </span>
                <select
                  value={taskType}
                  onChange={(e) => setTaskType(e.target.value as TaskType)}
                  className="w-full rounded-md border px-3 py-2 text-[13.5px]"
                  style={{
                    backgroundColor: 'var(--surface-subtle)',
                    borderColor: 'var(--border)',
                    color: 'var(--text)',
                  }}
                >
                  <option value="classification">Classification (categorical/discrete target)</option>
                  <option value="regression">Regression (continuous numeric target)</option>
                </select>
              </label>

              <label className="block text-[12.5px]">
                <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>
                  Primary selection metric (CV only)
                </span>
                <select
                  value={primaryMetric}
                  onChange={(e) => setPrimaryMetric(e.target.value)}
                  className="w-full rounded-md border px-3 py-2 text-[13.5px]"
                  style={{
                    backgroundColor: 'var(--surface-subtle)',
                    borderColor: 'var(--border)',
                    color: 'var(--text)',
                  }}
                >
                  {metricsList.map((m) => (
                    <option key={m.key} value={m.key}>
                      {m.label}
                      {targetCheck?.recommended_metric === m.key ? ' (recommended)' : ''}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <div className="grid grid-cols-2 md:grid-cols-4 gap-3 pt-1 text-[12.5px]">
              <label className="block">
                <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>
                  Holdout split
                </span>
                <select
                  value={testSize}
                  onChange={(e) => setTestSize(Number(e.target.value))}
                  className="w-full rounded-md border px-2.5 py-1.5 tabular-nums"
                  style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
                >
                  <option value={0.15}>15% test</option>
                  <option value={0.2}>20% test</option>
                  <option value={0.25}>25% test</option>
                  <option value={0.3}>30% test</option>
                </select>
              </label>
              <label className="block">
                <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>
                  CV folds
                </span>
                <input
                  type="number"
                  min={2}
                  max={10}
                  value={cvFolds}
                  onChange={(e) => setCvFolds(Math.max(2, Math.min(10, Number(e.target.value) || 2)))}
                  className="w-full rounded-md border px-2.5 py-1.5 tabular-nums"
                  style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
                />
              </label>
              <label className="block">
                <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>
                  Random seed
                </span>
                <input
                  type="number"
                  min={0}
                  value={randomSeed}
                  onChange={(e) => setRandomSeed(Math.max(0, Number(e.target.value) || 0))}
                  className="w-full rounded-md border px-2.5 py-1.5 tabular-nums"
                  style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
                />
              </label>
              <label className="block">
                <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>
                  Budget (sec)
                </span>
                <input
                  type="number"
                  min={10}
                  max={600}
                  value={budgetSeconds}
                  onChange={(e) => setBudgetSeconds(Math.max(10, Math.min(600, Number(e.target.value) || 120)))}
                  className="w-full rounded-md border px-2.5 py-1.5 tabular-nums"
                  style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
                />
              </label>
            </div>

            <label
              className="flex items-start gap-2.5 rounded-md border px-3 py-2.5 text-[12.5px] cursor-pointer"
              style={{
                borderColor: tuneBestModel ? 'var(--accent-border)' : 'var(--border)',
                backgroundColor: tuneBestModel ? 'var(--accent-soft)' : 'var(--surface-subtle)',
              }}
            >
              <input
                type="checkbox"
                checked={tuneBestModel}
                onChange={(e) => setTuneBestModel(e.target.checked)}
                className="mt-0.5"
              />
              <span>
                <span className="font-semibold block" style={{ color: 'var(--text)' }}>
                  Quick-tune winning model (RandomizedSearchCV)
                </span>
                <span style={{ color: 'var(--text-secondary)' }}>
                  Tests up to 6 hyperparameter combinations strictly inside training CV and keeps tuned values only if CV improves.
                </span>
              </span>
            </label>

            {budgetSeconds < 60 && (
              <AlertBox tone="warning">
                Low compute budget ({budgetSeconds}s) may skip slower models on larger files. 120s+ is recommended to finish all algorithms.
              </AlertBox>
            )}

            {allDatasets.filter((d) => d.dataset_id !== profile.dataset_id).length > 0 && (
              <div className="pt-3 border-t grid grid-cols-1 md:grid-cols-2 gap-3 text-[12.5px]" style={{ borderColor: 'var(--border)' }}>
                <label className="block">
                  <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>
                    External validation dataset (optional)
                  </span>
                  <select
                    value={valDatasetId}
                    onChange={(e) => setValDatasetId(e.target.value)}
                    className="w-full rounded-md border px-2.5 py-1.5 font-mono-code"
                    style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
                  >
                    <option value="">Use {cvFolds}-fold cross-validation</option>
                    {allDatasets
                      .filter((d) => d.dataset_id !== profile.dataset_id)
                      .map((d) => (
                        <option key={d.dataset_id} value={d.dataset_id}>
                          {d.filename} ({d.row_count} rows)
                        </option>
                      ))}
                  </select>
                </label>
                <label className="block">
                  <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>
                    External final test dataset (optional)
                  </span>
                  <select
                    value={testDatasetId}
                    onChange={(e) => setTestDatasetId(e.target.value)}
                    className="w-full rounded-md border px-2.5 py-1.5 font-mono-code"
                    style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
                  >
                    <option value="">Auto holdout split ({Math.round(testSize * 100)}%)</option>
                    {allDatasets
                      .filter((d) => d.dataset_id !== profile.dataset_id && d.dataset_id !== valDatasetId)
                      .map((d) => (
                        <option key={d.dataset_id} value={d.dataset_id}>
                          {d.filename} ({d.row_count} rows)
                        </option>
                      ))}
                  </select>
                </label>
              </div>
            )}
          </Panel>

          {/* Single model quick picker */}
          {mode === 'single' && (
            <Panel className="p-5 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>
                  3. Select one model to run
                </h3>
                <Badge tone="accent">1 model only</Badge>
              </div>
              <p className="text-[12.5px]" style={{ color: 'var(--text-secondary)' }}>
                Trains, cross-validates, evaluates, and returns results for only the algorithm you pick below.
              </p>
              <select
                value={singleModel}
                onChange={(e) => setSingleModel(e.target.value)}
                aria-label="Select single model"
                className="w-full max-w-md rounded-md border px-3 py-2 text-[13.5px]"
                style={{
                  backgroundColor: 'var(--surface-subtle)',
                  borderColor: 'var(--accent-border)',
                  color: 'var(--text)',
                }}
              >
                {modelsCatalog.map((m) => (
                  <option key={m.key} value={m.key}>
                    {m.display_name}
                    {m.family ? ` · ${m.family}` : ''}
                    {m.speed ? ` (${m.speed})` : ''}
                  </option>
                ))}
              </select>
              {(() => {
                const chosen = modelsCatalog.find((m) => m.key === singleModel)
                if (!chosen) return null
                return (
                  <div className="text-[12.5px] flex flex-wrap items-center gap-2 pt-1" style={{ color: 'var(--text-secondary)' }}>
                    {chosen.family && <Badge>{chosen.family}</Badge>}
                    {chosen.speed && (
                      <Badge tone={chosen.speed === 'fast' ? 'success' : chosen.speed === 'medium' ? 'neutral' : 'warning'}>
                        {chosen.speed}
                      </Badge>
                    )}
                    <span>{chosen.description}</span>
                  </div>
                )
              })()}
            </Panel>
          )}

          {/* Custom mode options */}
          {mode === 'custom' && (
            <Panel className="p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>
                  3. Candidate algorithms & custom preparation
                </h3>
                <div className="flex flex-wrap items-center gap-1.5">
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() => setSelectedModels([])}
                  >
                    Clear
                  </Button>
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() =>
                      setSelectedModels(
                        modelsCatalog.filter((m) => m.speed === 'fast').map((m) => m.key),
                      )
                    }
                  >
                    Fast only
                  </Button>
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() =>
                      setSelectedModels(
                        modelsCatalog.filter((m) => m.speed !== 'heavy').map((m) => m.key),
                      )
                    }
                  >
                    Balanced
                  </Button>
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() => setSelectedModels(modelsCatalog.map((m) => m.key))}
                  >
                    Select all ({modelsCatalog.length})
                  </Button>
                </div>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                {modelsCatalog.map((m) => {
                  const checked = selectedModels.includes(m.key)
                  return (
                    <label
                      key={m.key}
                      className="flex items-start gap-2.5 rounded-lg border p-3 text-[12.5px] cursor-pointer"
                      style={{
                        borderColor: checked ? 'var(--accent-border)' : 'var(--border)',
                        backgroundColor: checked ? 'var(--accent-soft)' : 'var(--surface-subtle)',
                      }}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={(e) => {
                          if (e.target.checked) {
                            setSelectedModels([...selectedModels, m.key])
                          } else {
                            setSelectedModels(selectedModels.filter((k) => k !== m.key))
                          }
                        }}
                        className="mt-0.5"
                      />
                      <span className="min-w-0 flex-1">
                        <span className="font-semibold flex flex-wrap items-center justify-between gap-1.5" style={{ color: 'var(--text)' }}>
                          <span className="flex flex-wrap items-center gap-1.5">
                            {m.display_name}
                            {m.is_baseline && <Badge tone="neutral">baseline</Badge>}
                            {m.family && !m.is_baseline && <Badge>{m.family}</Badge>}
                            {m.speed && (
                              <Badge tone={m.speed === 'fast' ? 'success' : m.speed === 'medium' ? 'neutral' : 'warning'}>
                                {m.speed}
                              </Badge>
                            )}
                          </span>
                          <button
                            type="button"
                            onClick={(e) => {
                              e.preventDefault()
                              setSelectedModels([m.key])
                            }}
                            className="text-[11px] font-medium px-1.5 py-0.5 rounded border cursor-pointer hover:opacity-80"
                            style={{ borderColor: 'var(--border)', color: 'var(--accent-strong)', backgroundColor: 'var(--surface)' }}
                          >
                            Only
                          </button>
                        </span>
                        <span className="block mt-0.5" style={{ color: 'var(--text-secondary)' }}>
                          {m.description}
                        </span>
                      </span>
                    </label>
                  )
                })}
              </div>

              <div className="pt-3 border-t grid grid-cols-2 md:grid-cols-4 gap-3 text-[12.5px]" style={{ borderColor: 'var(--border)' }}>
                <label>
                  <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>Numeric impute</span>
                  <select
                    value={preprocessingOptions.numeric_impute}
                    onChange={(e) =>
                      onChangePreprocessing({
                        ...preprocessingOptions,
                        numeric_impute: e.target.value as PreprocessingOptions['numeric_impute'],
                      })
                    }
                    className="w-full rounded-md border px-2 py-1.5"
                    style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
                  >
                    <option value="median">Median</option>
                    <option value="mean">Mean</option>
                    <option value="most_frequent">Most frequent</option>
                  </select>
                </label>
                <label>
                  <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>Scaling</span>
                  <select
                    value={preprocessingOptions.numeric_scaling}
                    onChange={(e) =>
                      onChangePreprocessing({
                        ...preprocessingOptions,
                        numeric_scaling: e.target.value as PreprocessingOptions['numeric_scaling'],
                      })
                    }
                    className="w-full rounded-md border px-2 py-1.5"
                    style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
                  >
                    <option value="standard">Standard</option>
                    <option value="minmax">MinMax</option>
                    <option value="none">None</option>
                  </select>
                </label>
                <label>
                  <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>Encoding</span>
                  <select
                    value={preprocessingOptions.categorical_encoding}
                    onChange={(e) =>
                      onChangePreprocessing({
                        ...preprocessingOptions,
                        categorical_encoding: e.target.value as PreprocessingOptions['categorical_encoding'],
                      })
                    }
                    className="w-full rounded-md border px-2 py-1.5"
                    style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
                  >
                    <option value="onehot">One-Hot</option>
                    <option value="ordinal">Ordinal</option>
                  </select>
                </label>
                <label>
                  <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>Outliers</span>
                  <select
                    value={preprocessingOptions.outlier_strategy}
                    onChange={(e) =>
                      onChangePreprocessing({
                        ...preprocessingOptions,
                        outlier_strategy: e.target.value as PreprocessingOptions['outlier_strategy'],
                      })
                    }
                    className="w-full rounded-md border px-2 py-1.5"
                    style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
                  >
                    <option value="none">Off (default)</option>
                    <option value="clip_iqr">Clip IQR (1.5×)</option>
                  </select>
                </label>
              </div>
            </Panel>
          )}
        </div>

        {/* Right: summary card */}
        <Panel className="xl:col-span-4 p-5 space-y-4 sticky top-6">
          <h3 className="text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>
            Experiment plan summary
          </h3>
          <dl className="space-y-2 text-[13px] tabular-nums">
            {[
              ['Dataset', profile.filename],
              ['Target', targetColumn || 'Not selected'],
              ['Task', taskType],
              ['Included features', `${includedCount} of ${profile.column_count - (targetColumn ? 1 : 0)}`],
              ['Primary metric', primaryMetric],
              ['Validation', `${cvFolds}-fold CV + ${Math.round(testSize * 100)}% holdout`],
              ['Random seed', String(randomSeed)],
              [
                'Models',
                mode === 'single'
                  ? modelsCatalog.find((m) => m.key === singleModel)?.display_name || '1 selected'
                  : mode === 'custom'
                    ? `${selectedModels.length} selected`
                    : `${modelsCatalog.length} installed`,
              ],
              ['Quick-tune winner', tuneBestModel ? 'Enabled (6 trials)' : 'Off'],
              ['Budget', `${budgetSeconds} s`],
              ['Outlier clipping', preprocessingOptions.outlier_strategy === 'clip_iqr' ? 'Enabled (IQR)' : 'Off'],
              ['Drop duplicates', preprocessingOptions.drop_duplicates ? 'Enabled' : 'Off'],
            ].map(([k, v]) => (
              <div key={k} className="flex items-center justify-between gap-2 border-b pb-1.5 last:border-b-0" style={{ borderColor: 'var(--border)' }}>
                <dt style={{ color: 'var(--text-muted)' }}>{k}</dt>
                <dd className="font-medium font-mono-code text-[12px] text-right truncate max-w-[190px]" style={{ color: 'var(--text)' }}>
                  {v}
                </dd>
              </div>
            ))}
          </dl>

          <div
            className="rounded-md p-3 text-[12px] flex items-start gap-2"
            style={{ backgroundColor: 'var(--surface-subtle)', color: 'var(--text-secondary)' }}
          >
            <AlertTriangle size={14} className="shrink-0 mt-0.5" style={{ color: 'var(--accent)' }} />
            <span>
              Model selection uses <strong>cross-validation scores only</strong>. The holdout test set stays untouched until the final evaluation step.
            </span>
          </div>

          {error && (
            <AlertBox tone="error" title={error.message}>
              {error.hint || 'Adjust the configuration and try again.'}
            </AlertBox>
          )}

          <Button
            variant="primary"
            className="w-full"
            disabled={
              submitting ||
              !targetColumn ||
              includedCount === 0 ||
              (mode === 'single' && !singleModel) ||
              (mode === 'custom' && selectedModels.length === 0) ||
              (targetCheck !== null && !targetCheck.can_train)
            }
            onClick={() => void handleStart()}
          >
            <Play size={15} />
            {submitting ? 'Starting training…' : 'Start Training'}
          </Button>
        </Panel>
      </div>
    </div>
  )
}
