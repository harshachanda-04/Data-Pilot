import React, { useEffect, useState } from 'react'
import { RotateCcw, Sparkles } from 'lucide-react'
import { PlotlyChart } from '../../components/PlotlyChart'
import { AlertBox, Badge, Button, Panel, SectionHeader } from '../../components/ui'
import { api, ApiError, formatMetric } from '../../lib/api'
import type { ColumnProfile, ExperimentResponse, PredictResponse } from '../../types/api'

interface PredictPanelProps {
  experiment: ExperimentResponse
  dark: boolean
}

export const PredictPanel: React.FC<PredictPanelProps> = ({ experiment, dark }) => {
  const [columns, setColumns] = useState<ColumnProfile[]>([])
  const [values, setValues] = useState<Record<string, string>>({})
  const [result, setResult] = useState<PredictResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const features = experiment.config.included_features ?? []
  const winner = experiment.models.find((m) => m.selected)
  const holdoutRmse = winner?.holdout_metrics?.rmse?.value ?? null

  function buildDefaults(cols: ColumnProfile[]): Record<string, string> {
    const map = new Map(cols.map((c) => [c.name, c]))
    const init: Record<string, string> = {}
    for (const name of features) {
      const col = map.get(name)
      if (!col) {
        init[name] = ''
      } else if (col.inferred_type === 'numeric' && col.numeric_stats?.median !== null && col.numeric_stats?.median !== undefined) {
        init[name] = String(col.numeric_stats.median)
      } else if (col.top_values.length > 0) {
        init[name] = col.top_values[0].value
      } else if (col.sample_values.length > 0) {
        init[name] = col.sample_values[0]
      } else {
        init[name] = ''
      }
    }
    return init
  }

  useEffect(() => {
    let active = true
    api
      .getDataset(experiment.dataset_id)
      .then((prof) => {
        if (!active) return
        setColumns(prof.columns)
        setValues(buildDefaults(prof.columns))
      })
      .catch(() => {
        if (!active) return
        const fallback: Record<string, string> = {}
        for (const f of features) fallback[f] = ''
        setValues(fallback)
      })
    return () => {
      active = false
    }
  }, [experiment.experiment_id, experiment.dataset_id])

  const colMap = new Map(columns.map((c) => [c.name, c]))

  async function handlePredict(e: React.FormEvent) {
    e.preventDefault()
    setLoading(true)
    setError(null)
    try {
      const res = await api.predictRow(experiment.experiment_id, values)
      setResult(res)
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Prediction failed.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-4">
      <SectionHeader
        title="Try live prediction"
        subtitle={`Runs the real exported pipeline (${experiment.selected_model_name ?? 'selected model'}). Leave any field blank to test fold-fitted imputation, or enter an unseen category.`}
        action={
          <Button
            size="sm"
            variant="secondary"
            onClick={() => {
              setValues(buildDefaults(columns))
              setResult(null)
              setError(null)
            }}
          >
            <RotateCcw size={14} /> Fill medians / modes
          </Button>
        }
      />

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
        <Panel className="xl:col-span-7 p-5">
          <form onSubmit={(e) => void handlePredict(e)} className="space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
              {features.map((name) => {
                const col = colMap.get(name)
                const isNum = col?.inferred_type === 'numeric'
                const hasShortCat = !isNum && col && col.top_values.length > 0 && col.unique_count <= 12
                return (
                  <label key={name} className="block text-[12.5px]">
                    <span className="flex items-center justify-between gap-2 mb-1">
                      <span className="font-mono-code font-medium truncate" style={{ color: 'var(--text)' }}>
                        {name}
                      </span>
                      {col && <Badge>{col.inferred_type}</Badge>}
                    </span>
                    <input
                      type="text"
                      list={hasShortCat ? `dl-${name}` : undefined}
                      value={values[name] ?? ''}
                      placeholder={isNum ? 'e.g. 42 (blank = impute)' : 'value (blank = impute)'}
                      onChange={(e) => setValues((prev) => ({ ...prev, [name]: e.target.value }))}
                      className="w-full rounded-lg border px-3 py-1.5 text-[13px] tabular-nums"
                      style={{
                        backgroundColor: 'var(--surface-subtle)',
                        borderColor: 'var(--border)',
                        color: 'var(--text)',
                      }}
                    />
                    {hasShortCat && (
                      <datalist id={`dl-${name}`}>
                        {col.top_values.map((v) => (
                          <option key={v.value} value={v.value} />
                        ))}
                      </datalist>
                    )}
                  </label>
                )
              })}
            </div>

            {error && <AlertBox tone="error">{error}</AlertBox>}

            <div className="flex flex-wrap items-center gap-2 pt-1">
              <Button type="submit" variant="primary" disabled={loading || experiment.status !== 'COMPLETED'}>
                <Sparkles size={15} />
                {loading ? 'Predicting…' : `Predict ${experiment.config.target_column}`}
              </Button>
              <Button
                type="button"
                variant="ghost"
                size="sm"
                onClick={() => {
                  const blank: Record<string, string> = {}
                  for (const f of features) blank[f] = ''
                  setValues(blank)
                }}
              >
                Clear all (test imputation)
              </Button>
            </div>
          </form>
        </Panel>

        <Panel className="xl:col-span-5 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>
              Prediction output
            </h3>
            <Badge tone="accent">{experiment.config.task_type}</Badge>
          </div>

          {!result ? (
            <div
              className="rounded-lg border border-dashed px-4 py-10 text-center text-[13px]"
              style={{ borderColor: 'var(--border-strong)', color: 'var(--text-muted)' }}
            >
              Adjust feature values on the left and click <strong>Predict</strong> to evaluate the fitted pipeline.
            </div>
          ) : (
            <div className="space-y-4 animate-view-enter">
              <div
                className="rounded-xl border p-4"
                style={{ backgroundColor: 'var(--accent-soft)', borderColor: 'var(--accent-border)' }}
              >
                <div className="text-[12px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                  Predicted <span className="font-mono-code">{result.target_column}</span>
                </div>
                <div className="text-[30px] font-semibold tracking-tight tabular-nums mt-0.5" style={{ color: 'var(--accent)' }}>
                  {typeof result.prediction === 'number'
                    ? formatMetric(result.prediction, 2)
                    : result.prediction}
                </div>
                {experiment.config.task_type === 'regression' && holdoutRmse !== null && (
                  <div className="text-[12px] mt-1 tabular-nums" style={{ color: 'var(--text-secondary)' }}>
                    Typical holdout error (±RMSE):{' '}
                    <strong>
                      {formatMetric(Number(result.prediction) - holdoutRmse, 1)} to{' '}
                      {formatMetric(Number(result.prediction) + holdoutRmse, 1)}
                    </strong>
                  </div>
                )}
              </div>

              {result.probabilities.length > 0 && (
                <PlotlyChart
                  data={[
                    {
                      type: 'bar',
                      orientation: 'h',
                      y: [...result.probabilities].reverse().map((p) => p.label),
                      x: [...result.probabilities].reverse().map((p) => +(p.probability * 100).toFixed(1)),
                      marker: { color: dark ? '#3b82f6' : '#2563eb' },
                      text: [...result.probabilities].reverse().map((p) => `${(p.probability * 100).toFixed(1)}%`),
                      textposition: 'auto',
                      hovertemplate: '%{y}: %{x:.1f}%<extra></extra>',
                    },
                  ]}
                  layout={{
                    title: { text: 'Predicted class probabilities (%)', font: { size: 13 } },
                    xaxis: { range: [0, 100], title: 'Probability %' },
                    margin: { l: 80, r: 20, t: 32, b: 36 },
                  }}
                  height={Math.max(180, result.probabilities.length * 46 + 80)}
                  dark={dark}
                  ariaLabel="Predicted class probabilities"
                />
              )}
            </div>
          )}
        </Panel>
      </div>
    </div>
  )
}
