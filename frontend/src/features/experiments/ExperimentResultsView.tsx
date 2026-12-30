import React, { useMemo, useState } from 'react'
import { Ban, Boxes, CheckCircle2, Clock, Download, Loader2, RefreshCw, XCircle } from 'lucide-react'
import { PlotlyChart } from '../../components/PlotlyChart'
import { AlertBox, Badge, Button, Panel, SectionHeader, StatCard } from '../../components/ui'
import { api, formatMetric, formatRelativeDate } from '../../lib/api'
import { ExplanationTimeline } from '../explanations/ExplanationTimeline'
import { ExportsView } from '../exports/ExportsView'
import { BatchPredictPanel } from './BatchPredictPanel'
import { NotebookView } from './NotebookView'
import { PredictPanel } from './PredictPanel'
import type { ExperimentResponse, OperationEvent, PredictionHistoryItem } from '../../types/api'

interface ExperimentResultsViewProps {
  experiment: ExperimentResponse
  events: OperationEvent[]
  dark: boolean
  onCancel: () => void
  onRerun: () => void
  onOpenExperiment?: (exp: ExperimentResponse) => void
}

const STAGES = [
  { key: 'VALIDATING', label: 'Validating' },
  { key: 'RUNNING', label: 'Cross-validation' },
  { key: 'SELECTING', label: 'Model selection' },
  { key: 'FINAL_EVALUATION', label: 'Holdout evaluation' },
  { key: 'COMPLETED', label: 'Completed' },
]

function stageIndex(status: ExperimentResponse['status']): number {
  const idx = STAGES.findIndex((s) => s.key === status)
  return idx >= 0 ? idx : 0
}

export const ExperimentResultsView: React.FC<ExperimentResultsViewProps> = ({
  experiment,
  events,
  dark,
  onCancel,
  onRerun,
  onOpenExperiment,
}) => {
  const [tab, setTab] = useState<'results' | 'predict' | 'notebook' | 'explanations' | 'exports'>('results')
  const [predMode, setPredMode] = useState<'manual' | 'batch'>('manual')
  const [predHistory, setPredHistory] = useState<PredictionHistoryItem[]>([])
  const [regStatus, setRegStatus] = useState<string | null>(null)
  const [expandedModel, setExpandedModel] = useState<string | null>(null)

  async function handleRegisterModel() {
    const defaultName = `${experiment.dataset_filename.replace(/\.(csv|xlsx)$/i, '')}-${experiment.config.target_column}`
    try {
      const fam = await api.registerModel({ name: defaultName, experiment_id: experiment.experiment_id })
      setRegStatus(`Registered ${fam.name} v${fam.versions[0]?.version ?? 1}`)
    } catch {
      setRegStatus('Registration failed')
    }
  }

  React.useEffect(() => {
    if (tab !== 'predict') return
    void api.getPredictionHistory().then(setPredHistory).catch(() => {})
  }, [tab, predMode])

  const isRunning = !['COMPLETED', 'FAILED', 'CANCELLED'].includes(experiment.status)
  const winner = experiment.models.find((m) => m.selected)
  const pipelineArtifact = experiment.artifacts.find((a) => a.kind === 'pipeline')
  const skippedModels = experiment.models.filter((m) => m.status === 'skipped')
  const failedModels = experiment.models.filter((m) => m.status === 'failed')
  const completedCount = experiment.models.filter((m) => m.status === 'completed').length
  const [retryingSkipped, setRetryingSkipped] = useState(false)

  async function handleRetrySkipped() {
    setRetryingSkipped(true)
    try {
      const nextBudget = Math.min(600, Math.max(120, experiment.config.compute_budget_seconds * 2))
      const created = await api.createExperiment({
        ...experiment.config,
        mode: 'custom',
        candidate_models: skippedModels.map((m) => m.model_key),
        compute_budget_seconds: nextBudget,
      })
      if (onOpenExperiment) {
        onOpenExperiment(created)
      } else {
        setRegStatus(`Started ${created.experiment_id} for ${skippedModels.length} skipped model(s)`)
      }
    } catch {
      setRegStatus('Could not start retry run')
    } finally {
      setRetryingSkipped(false)
    }
  }
  const secondaryKeys = useMemo(() => {
    if (experiment.config.task_type === 'classification') {
      return ['f1', 'accuracy', 'balanced_accuracy', 'roc_auc'].filter(
        (k) => k !== experiment.primary_metric,
      )
    }
    return ['rmse', 'mae', 'r2', 'mape'].filter((k) => k !== experiment.primary_metric)
  }, [experiment.config.task_type, experiment.primary_metric])

  const leaderboardChart = useMemo(() => {
    const done = experiment.models.filter(
      (m) => m.status === 'completed' && m.validation_metrics[experiment.primary_metric]?.value !== null,
    )
    if (done.length === 0) return null
    const rev = [...done].reverse()
    const accent = dark ? '#3b82f6' : '#2563eb'
    const neutral = dark ? '#3f3f46' : '#a1a1aa'
    return {
      data: [
        {
          type: 'bar',
          orientation: 'h',
          y: rev.map((m) => m.display_name),
          x: rev.map((m) => m.validation_metrics[experiment.primary_metric]?.value ?? 0),
          error_x: {
            type: 'data',
            array: rev.map((m) => m.validation_metrics[experiment.primary_metric]?.std ?? 0),
            visible: true,
            color: dark ? '#cbd5e1' : '#374151',
          },
          marker: { color: rev.map((m) => (m.selected ? accent : neutral)) },
          hovertemplate: '%{y}<br>CV ' + experiment.primary_metric + ': %{x:.4f}<extra></extra>',
        },
      ],
      layout: {
        title: { text: `Cross-validation ${experiment.primary_metric} (mean ± std)`, font: { size: 13 } },
        margin: { l: 190, r: 24, t: 36, b: 40 },
        xaxis: { title: experiment.primary_metric },
      },
    }
  }, [experiment.models, experiment.primary_metric, dark])

  const confusionChart = useMemo(() => {
    const cm = experiment.confusion_matrix
    if (!cm) return null
    return {
      data: [
        {
          type: 'heatmap',
          z: cm.matrix,
          x: cm.labels.map((l) => `Pred: ${l}`),
          y: cm.labels.map((l) => `True: ${l}`),
          colorscale: dark
            ? [
                [0, '#18181b'],
                [1, '#3b82f6'],
              ]
            : [
                [0, '#eff6ff'],
                [1, '#2563eb'],
              ],
          showscale: false,
          text: cm.matrix.map((row) => row.map((v) => String(v))),
          texttemplate: '%{text}',
          textfont: { size: 13 },
        },
      ],
      layout: {
        title: { text: 'Holdout confusion matrix', font: { size: 13 } },
        margin: { l: 90, r: 20, t: 36, b: 56 },
        yaxis: { autorange: 'reversed' },
      },
    }
  }, [experiment.confusion_matrix, dark])

  const regressionCharts = useMemo(() => {
    const diag = experiment.regression_diagnostic
    if (!diag) return null
    const minVal = Math.min(...diag.actual, ...diag.predicted)
    const maxVal = Math.max(...diag.actual, ...diag.predicted)
    return {
      actualVsPred: {
        data: [
          {
            type: 'scatter',
            mode: 'markers',
            x: diag.actual,
            y: diag.predicted,
            marker: { color: dark ? '#3b82f6' : '#2563eb', size: 6, opacity: 0.78 },
            name: 'Holdout rows',
          },
          {
            type: 'scatter',
            mode: 'lines',
            x: [minVal, maxVal],
            y: [minVal, maxVal],
            line: { color: dark ? '#94a3b8' : '#6b7280', dash: 'dash', width: 1.5 },
            name: 'Ideal',
          },
        ],
        layout: {
          title: { text: 'Actual vs predicted (holdout)', font: { size: 13 } },
          xaxis: { title: 'Actual' },
          yaxis: { title: 'Predicted' },
          showlegend: false,
        },
      },
      residuals: {
        data: [
          {
            type: 'scatter',
            mode: 'markers',
            x: diag.predicted,
            y: diag.residuals,
            marker: { color: dark ? '#fbbf24' : '#b45309', size: 6, opacity: 0.7 },
          },
          {
            type: 'scatter',
            mode: 'lines',
            x: [minVal, maxVal],
            y: [0, 0],
            line: { color: dark ? '#94a3b8' : '#6b7280', dash: 'dash', width: 1.5 },
          },
        ],
        layout: {
          title: { text: 'Residuals vs predicted', font: { size: 13 } },
          xaxis: { title: 'Predicted' },
          yaxis: { title: 'Residual (actual − pred)' },
          showlegend: false,
        },
      },
    }
  }, [experiment.regression_diagnostic, dark])

  const rocPrCharts = useMemo(() => {
    const roc = experiment.roc_curve
    const pr = experiment.pr_curve
    if (!roc && !pr) return null
    const accent = dark ? '#3b82f6' : '#2563eb'
    const refLine = dark ? '#71717a' : '#9ca3af'
    return {
      roc: roc
        ? {
            data: [
              {
                type: 'scatter',
                mode: 'lines',
                x: roc.x,
                y: roc.y,
                line: { color: accent, width: 2.2 },
                name: `ROC (AUC ${roc.score ?? '—'})`,
              },
              {
                type: 'scatter',
                mode: 'lines',
                x: [0, 1],
                y: [0, 1],
                line: { color: refLine, dash: 'dash', width: 1.2 },
                name: 'Random',
              },
            ],
            layout: {
              title: { text: `Holdout ROC curve (AUC = ${roc.score ?? '—'})`, font: { size: 13 } },
              xaxis: { title: 'False positive rate', range: [0, 1] },
              yaxis: { title: 'True positive rate', range: [0, 1] },
              showlegend: false,
            },
          }
        : null,
      pr: pr
        ? {
            data: [
              {
                type: 'scatter',
                mode: 'lines',
                x: pr.x,
                y: pr.y,
                line: { color: dark ? '#22c55e' : '#16a34a', width: 2.2 },
                name: `PR (AP ${pr.score ?? '—'})`,
              },
            ],
            layout: {
              title: { text: `Holdout Precision-Recall curve (AP = ${pr.score ?? '—'})`, font: { size: 13 } },
              xaxis: { title: 'Recall', range: [0, 1] },
              yaxis: { title: 'Precision', range: [0, 1] },
              showlegend: false,
            },
          }
        : null,
    }
  }, [experiment.roc_curve, experiment.pr_curve, dark])

  const importanceChart = useMemo(() => {
    if (!experiment.feature_importances.length) return null
    const items = [...experiment.feature_importances].slice(0, 12).reverse()
    return {
      data: [
        {
          type: 'bar',
          orientation: 'h',
          x: items.map((i) => i.importance),
          y: items.map((i) => i.feature),
          marker: { color: dark ? '#3b82f6' : '#2563eb' },
        },
      ],
      layout: {
        title: { text: 'Permutation feature importance (holdout)', font: { size: 13 } },
        margin: { l: 150, r: 20, t: 36, b: 38 },
        xaxis: { title: 'Mean score drop when shuffled' },
      },
    }
  }, [experiment.feature_importances, dark])

  const activeStage = stageIndex(experiment.status)

  return (
    <div className="space-y-5">
      <SectionHeader
        title={`Experiment ${experiment.experiment_id}`}
        subtitle={`${experiment.dataset_filename} · target: ${experiment.config.target_column} · ${experiment.config.task_type} · seed ${experiment.config.random_seed}`}
        action={
          <div className="flex flex-wrap items-center gap-2">
            {experiment.status === 'COMPLETED' && (
              <>
                {pipelineArtifact && (
                  <a href={api.downloadUrl(pipelineArtifact.artifact_id)} className="inline-flex">
                    <Button size="sm" variant="secondary">
                      <Download size={14} /> Download model (.joblib)
                    </Button>
                  </a>
                )}
                <Button size="sm" variant="primary" onClick={() => void handleRegisterModel()}>
                  <Boxes size={14} /> {regStatus ?? 'Register model'}
                </Button>
              </>
            )}
            {isRunning ? (
              <Button size="sm" variant="danger" onClick={onCancel}>
                <Ban size={14} /> Cancel
              </Button>
            ) : (
              <Button size="sm" variant="secondary" onClick={onRerun}>
                <RefreshCw size={14} /> Configure new run
              </Button>
            )}
          </div>
        }
      />

      {/* Named stage bar (no fake percentages!) */}
      <Panel className="p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div className="flex items-center gap-2 text-[13.5px] font-semibold" style={{ color: 'var(--text)' }}>
            {isRunning && <Loader2 size={16} className="animate-spin" style={{ color: 'var(--accent)' }} />}
            {experiment.status === 'COMPLETED' && <CheckCircle2 size={16} style={{ color: 'var(--success)' }} />}
            {experiment.status === 'FAILED' && <XCircle size={16} style={{ color: 'var(--error)' }} />}
            {experiment.status === 'CANCELLED' && <Ban size={16} style={{ color: 'var(--warning)' }} />}
            <span>{experiment.stage_label}</span>
          </div>
          <div className="flex items-center gap-2 text-[12px] tabular-nums" style={{ color: 'var(--text-muted)' }}>
            <Clock size={13} />
            {experiment.elapsed_ms > 0 ? `${(experiment.elapsed_ms / 1000).toFixed(1)} s` : 'running…'}
            <Badge
              tone={
                experiment.status === 'COMPLETED'
                  ? 'success'
                  : experiment.status === 'FAILED'
                    ? 'error'
                    : experiment.status === 'CANCELLED'
                      ? 'warning'
                      : 'accent'
              }
            >
              {experiment.status}
            </Badge>
          </div>
        </div>
        {isRunning && (
          <div
            className="h-1 rounded-full overflow-hidden mb-3"
            style={{ backgroundColor: 'var(--border)' }}
          >
            <div className="h-full w-1/3 animate-indeterminate" style={{ backgroundColor: 'var(--accent)' }} />
          </div>
        )}
        <div className="grid grid-cols-5 gap-2">
          {STAGES.map((s, idx) => {
            const done = experiment.status === 'COMPLETED' || idx < activeStage
            const current = isRunning && idx === activeStage
            return (
              <div key={s.key} className="space-y-1">
                <div
                  className="h-1.5 rounded-full"
                  style={{
                    backgroundColor: done
                      ? 'var(--success)'
                      : current
                        ? 'var(--accent)'
                        : 'var(--border)',
                  }}
                />
                <div
                  className="text-[11px] font-medium truncate"
                  style={{ color: done || current ? 'var(--text)' : 'var(--text-muted)' }}
                >
                  {s.label}
                </div>
              </div>
            )
          })}
        </div>
        {experiment.current_model && (
          <div className="text-[12px] mt-2" style={{ color: 'var(--text-secondary)' }}>
            Active model: <span className="font-medium">{experiment.current_model}</span>
          </div>
        )}
      </Panel>

      {experiment.error_message && (
        <AlertBox tone="error" title="Experiment failed">
          {experiment.error_message}
        </AlertBox>
      )}

      {experiment.warnings.length > 0 && (
        <AlertBox tone="warning" title="Validation notes">
          <ul className="list-disc pl-4 space-y-0.5 text-[12.5px]">
            {experiment.warnings.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </AlertBox>
      )}

      {/* Workspace sub-tabs */}
      <div className="flex flex-wrap gap-1 border-b" style={{ borderColor: 'var(--border)' }}>
        {[
          { key: 'results', label: `Results & leaderboard (${experiment.models.length})` },
          ...(experiment.status === 'COMPLETED' ? [{ key: 'predict', label: 'Try prediction' }] : []),
          ...(experiment.status === 'COMPLETED' ? [{ key: 'notebook', label: 'Notebook & commands' }] : []),
          { key: 'explanations', label: `Explanations (${events.length})` },
          { key: 'exports', label: `Exports (${experiment.artifacts.length})` },
        ].map((item) => (
          <button
            key={item.key}
            onClick={() => setTab(item.key as typeof tab)}
            className="px-3.5 py-2 text-[13px] font-medium border-b-2 -mb-px cursor-pointer"
            style={{
              borderColor: tab === item.key ? 'var(--accent)' : 'transparent',
              color: tab === item.key ? 'var(--accent)' : 'var(--text-secondary)',
            }}
          >
            {item.label}
          </button>
        ))}
      </div>

      {tab === 'results' && (
        <div className="space-y-5">
          {experiment.status === 'COMPLETED' && winner && (
            <>
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                <StatCard
                  label="Selected candidate (CV)"
                  value={winner.display_name}
                  detail="Best observed under CV metric"
                />
                <StatCard
                  label={`CV ${experiment.primary_metric}`}
                  value={formatMetric(winner.validation_metrics[experiment.primary_metric]?.value)}
                  detail={`± ${formatMetric(winner.validation_metrics[experiment.primary_metric]?.std)} · ${experiment.validation_strategy ?? ''}`}
                />
                <StatCard
                  label={`Holdout ${experiment.primary_metric}`}
                  value={formatMetric(winner.holdout_metrics[experiment.primary_metric]?.value)}
                  detail={`${experiment.holdout_row_count ?? 0} untouched test rows`}
                />
                <StatCard
                  label="Train / Holdout rows"
                  value={`${experiment.train_row_count ?? 0} / ${experiment.holdout_row_count ?? 0}`}
                  detail={`Seed ${experiment.config.random_seed}`}
                />
              </div>

              <AlertBox tone="info">
                <strong>Honest evaluation note:</strong> {winner.display_name} is the best observed candidate under{' '}
                <span className="font-mono-code">{experiment.primary_metric}</span> with{' '}
                {experiment.validation_strategy}. Holdout scores were computed once after selection and do not guarantee future real-world accuracy.
              </AlertBox>

              {experiment.tuning_summary && (
                <AlertBox tone={experiment.tuning_summary.improved ? 'success' : 'info'} title="Hyperparameter quick-tune">
                  <div className="text-[12.5px]">
                    Tested {experiment.tuning_summary.iterations} combinations on{' '}
                    <strong>{experiment.tuning_summary.model_name}</strong>: CV {experiment.tuning_summary.metric}{' '}
                    <span className="font-mono-code">
                      {formatMetric(experiment.tuning_summary.before_cv)} → {formatMetric(experiment.tuning_summary.tuned_cv)}
                    </span>{' '}
                    ({experiment.tuning_summary.improved ? 'kept tuned parameters' : 'kept default parameters'}).
                  </div>
                </AlertBox>
              )}
            </>
          )}

          {experiment.status === 'COMPLETED' && skippedModels.length > 0 && (
            <AlertBox tone="warning" title={`${skippedModels.length} model(s) skipped`}>
              <div className="flex flex-wrap items-center justify-between gap-3 text-[12.5px]">
                <span>
                  Skipped:{' '}
                  <strong className="font-mono-code">
                    {skippedModels.map((m) => m.display_name).join(', ')}
                  </strong>
                  . Click a row below to see each exact reason.
                </span>
                <Button size="sm" variant="secondary" disabled={retryingSkipped} onClick={() => void handleRetrySkipped()}>
                  <RefreshCw size={13} /> {retryingSkipped ? 'Starting…' : 'Run skipped (2× budget)'}
                </Button>
              </div>
            </AlertBox>
          )}

          {/* Leaderboard table */}
          <Panel className="overflow-hidden">
            <div className="px-4 py-3 border-b flex flex-wrap items-center justify-between gap-2" style={{ borderColor: 'var(--border)' }}>
              <div>
                <h3 className="text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>
                  Model leaderboard
                </h3>
                <p className="text-[12px]" style={{ color: 'var(--text-muted)' }}>
                  Cross-validation metrics (used for selection) are kept separate from holdout metrics (reported only for the selected model).
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                <Badge tone="success">{completedCount} completed</Badge>
                {skippedModels.length > 0 && <Badge tone="warning">{skippedModels.length} skipped</Badge>}
                {failedModels.length > 0 && <Badge tone="error">{failedModels.length} failed</Badge>}
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-[12.5px] tabular-nums">
                <thead>
                  <tr style={{ backgroundColor: 'var(--surface-subtle)' }}>
                    <th className="px-4 py-2.5 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Model</th>
                    <th className="px-3 py-2.5 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Status</th>
                    <th className="px-3 py-2.5 border-b font-medium text-right" style={{ borderColor: 'var(--border)', color: 'var(--accent)' }}>
                      CV {experiment.primary_metric}
                    </th>
                    {secondaryKeys.slice(0, 2).map((k) => (
                      <th key={k} className="px-3 py-2.5 border-b font-medium text-right" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>
                        CV {k}
                      </th>
                    ))}
                    <th className="px-3 py-2.5 border-b font-medium text-right" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>
                      Holdout {experiment.primary_metric}
                    </th>
                    <th className="px-3 py-2.5 border-b font-medium text-right" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>
                      Fit time
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {experiment.models.length === 0 ? (
                    <tr>
                      <td className="px-4 py-6 text-center" colSpan={7} style={{ color: 'var(--text-muted)' }}>
                        Waiting for candidate models to finish cross-validation…
                      </td>
                    </tr>
                  ) : (
                    experiment.models.map((m) => {
                      const open = expandedModel === m.model_key
                      const cvPrim = m.validation_metrics[experiment.primary_metric]
                      const holdPrim = m.holdout_metrics[experiment.primary_metric]
                      return (
                        <React.Fragment key={m.model_key}>
                          <tr
                            onClick={() => setExpandedModel(open ? null : m.model_key)}
                            className="dp-row-hover border-b cursor-pointer"
                            style={{
                              borderColor: 'var(--border)',
                              backgroundColor: m.selected ? 'var(--accent-soft)' : 'transparent',
                            }}
                          >
                            <td className="px-4 py-2.5 font-medium" style={{ color: 'var(--text)' }}>
                              <div className="flex flex-wrap items-center gap-1.5">
                                <span>{m.display_name}</span>
                                {m.selected && <Badge tone="accent">selected</Badge>}
                                {m.is_baseline && <Badge tone="neutral">baseline</Badge>}
                              </div>
                            </td>
                            <td className="px-3 py-2.5">
                              <Badge
                                tone={
                                  m.status === 'completed'
                                    ? 'success'
                                    : m.status === 'failed'
                                      ? 'error'
                                      : 'warning'
                                }
                              >
                                {m.status}
                              </Badge>
                            </td>
                            <td className="px-3 py-2.5 text-right font-semibold" style={{ color: 'var(--text)' }}>
                              {cvPrim?.value !== null && cvPrim?.value !== undefined
                                ? `${formatMetric(cvPrim.value)} ± ${formatMetric(cvPrim.std, 3)}`
                                : 'n/a'}
                            </td>
                            {secondaryKeys.slice(0, 2).map((k) => {
                              const mv = m.validation_metrics[k]
                              return (
                                <td key={k} className="px-3 py-2.5 text-right" style={{ color: 'var(--text-secondary)' }} title={mv?.unavailable_reason ?? undefined}>
                                  {mv?.value !== null && mv?.value !== undefined ? formatMetric(mv.value) : 'n/a'}
                                </td>
                              )
                            })}
                            <td className="px-3 py-2.5 text-right font-medium" style={{ color: 'var(--text)' }}>
                              {m.selected ? formatMetric(holdPrim?.value) : '—'}
                            </td>
                            <td className="px-3 py-2.5 text-right" style={{ color: 'var(--text-muted)' }}>
                              {m.fit_duration_ms > 0 ? `${(m.fit_duration_ms / 1000).toFixed(2)} s` : '—'}
                            </td>
                          </tr>
                          {open && (
                            <tr style={{ backgroundColor: 'var(--surface-subtle)' }}>
                              <td colSpan={7} className="px-4 py-3 text-[12px] border-b" style={{ borderColor: 'var(--border)' }}>
                                {m.failure_reason ? (
                                  <div style={{ color: 'var(--error)' }}>Failure reason: {m.failure_reason}</div>
                                ) : (
                                  <div className="space-y-1.5">
                                    <div className="font-semibold" style={{ color: 'var(--text)' }}>
                                      Model parameters
                                    </div>
                                    <pre className="font-mono-code m-0 overflow-x-auto" style={{ color: 'var(--text-secondary)' }}>
                                      {JSON.stringify(m.parameters, null, 2)}
                                    </pre>
                                  </div>
                                )}
                              </td>
                            </tr>
                          )}
                        </React.Fragment>
                      )
                    })
                  )}
                </tbody>
              </table>
            </div>
          </Panel>

          {/* Diagnostic charts */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {leaderboardChart && (
              <Panel className="p-4">
                <PlotlyChart
                  data={leaderboardChart.data}
                  layout={leaderboardChart.layout}
                  height={280}
                  dark={dark}
                  ariaLabel="Model cross-validation leaderboard comparison"
                />
              </Panel>
            )}
            {confusionChart && (
              <Panel className="p-4">
                <PlotlyChart
                  data={confusionChart.data}
                  layout={confusionChart.layout}
                  height={280}
                  dark={dark}
                  ariaLabel="Holdout confusion matrix heatmap"
                />
              </Panel>
            )}
            {rocPrCharts?.roc && (
              <Panel className="p-4">
                <PlotlyChart
                  data={rocPrCharts.roc.data}
                  layout={rocPrCharts.roc.layout}
                  height={280}
                  dark={dark}
                  ariaLabel="Holdout ROC curve"
                />
              </Panel>
            )}
            {rocPrCharts?.pr && (
              <Panel className="p-4">
                <PlotlyChart
                  data={rocPrCharts.pr.data}
                  layout={rocPrCharts.pr.layout}
                  height={280}
                  dark={dark}
                  ariaLabel="Holdout Precision-Recall curve"
                />
              </Panel>
            )}
            {regressionCharts && (
              <>
                <Panel className="p-4">
                  <PlotlyChart
                    data={regressionCharts.actualVsPred.data}
                    layout={regressionCharts.actualVsPred.layout}
                    height={280}
                    dark={dark}
                    ariaLabel="Actual versus predicted scatter plot"
                  />
                </Panel>
                <Panel className="p-4">
                  <PlotlyChart
                    data={regressionCharts.residuals.data}
                    layout={regressionCharts.residuals.layout}
                    height={280}
                    dark={dark}
                    ariaLabel="Residuals versus predicted plot"
                  />
                </Panel>
              </>
            )}
            {importanceChart && (
              <Panel className="p-4 lg:col-span-2">
                <PlotlyChart
                  data={importanceChart.data}
                  layout={importanceChart.layout}
                  height={300}
                  dark={dark}
                  ariaLabel="Permutation feature importance on holdout set"
                />
              </Panel>
            )}
          </div>
        </div>
      )}

      {tab === 'predict' && experiment.status === 'COMPLETED' && (
        <div className="space-y-4">
          <div className="inline-flex rounded-md border p-0.5 text-[12.5px]" style={{ borderColor: 'var(--border)', backgroundColor: 'var(--surface-subtle)' }}>
            {(['manual', 'batch'] as const).map((m) => (
              <button
                key={m}
                onClick={() => setPredMode(m)}
                className="px-3 py-1 rounded font-medium cursor-pointer"
                style={{
                  backgroundColor: predMode === m ? 'var(--surface)' : 'transparent',
                  color: predMode === m ? 'var(--text)' : 'var(--text-muted)',
                }}
              >
                {m === 'manual' ? 'Manual prediction' : 'Batch CSV / XLSX'}
              </button>
            ))}
          </div>

          {predMode === 'manual' ? (
            <PredictPanel experiment={experiment} dark={dark} />
          ) : (
            <BatchPredictPanel experiment={experiment} />
          )}

          {predHistory.length > 0 && (
            <Panel className="overflow-hidden">
              <div className="px-4 py-2.5 border-b text-[13px] font-semibold" style={{ borderColor: 'var(--border)', color: 'var(--text)' }}>
                Prediction history ({predHistory.length})
              </div>
              <div className="divide-y text-[12px]" style={{ borderColor: 'var(--border)' }}>
                {predHistory.slice(0, 8).map((h) => (
                  <div key={h.id} className="px-4 py-2 flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Badge tone={h.mode === 'batch' ? 'accent' : 'neutral'}>{h.mode}</Badge>
                      <span style={{ color: 'var(--text)' }}>{h.summary}</span>
                    </div>
                    <div className="flex items-center gap-3 tabular-nums" style={{ color: 'var(--text-muted)' }}>
                      {h.download_url && (
                        <a href={api.resolveUrl(h.download_url)} className="hover:underline" style={{ color: 'var(--accent-strong)' }}>
                          Download CSV
                        </a>
                      )}
                      <span>{formatRelativeDate(h.created_at)}</span>
                    </div>
                  </div>
                ))}
              </div>
            </Panel>
          )}
        </div>
      )}
      {tab === 'notebook' && experiment.status === 'COMPLETED' && (
        <NotebookView experiment={experiment} />
      )}
      {tab === 'explanations' && <ExplanationTimeline events={events} />}
      {tab === 'exports' && <ExportsView experiment={experiment} />}
    </div>
  )
}
