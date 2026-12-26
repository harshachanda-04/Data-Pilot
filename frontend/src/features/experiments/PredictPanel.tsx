import React, { useEffect, useRef, useState } from 'react'
import { RotateCcw, Shuffle, Sparkles, Trash2 } from 'lucide-react'
import { AlertBox, Badge, Button, Panel, SectionHeader } from '../../components/ui'
import { api, ApiError, formatMetric } from '../../lib/api'
import type { ColumnProfile, ExperimentResponse, PredictResponse } from '../../types/api'

interface PredictPanelProps {
  experiment: ExperimentResponse
  dark: boolean
}

interface SessionRun {
  prediction: string | number
  pctLabel: string
  actualHint: string | null
  sampleInputs: Record<string, string>
}

const SpeedometerGauge: React.FC<{
  percent: number
  primaryLabel: string
  subLabel: string
  caption?: string
  dark: boolean
}> = ({ percent, primaryLabel, subLabel, caption, dark }) => {
  const clamped = Math.max(0, Math.min(100, percent))
  const radius = 84
  const cx = 120
  const cy = 114
  const arcLen = Math.PI * radius
  const dashOffset = arcLen * (1 - clamped / 100)
  // Angle maps 0% -> -90deg (left) and 100% -> +90deg (right)
  const needleAngle = -90 + (clamped / 100) * 180

  const strokeColor =
    clamped >= 70 ? '#22c55e' : clamped >= 40 ? '#3b82f6' : '#eab308'
  const trackColor = dark ? '#27272a' : '#e4e4e7'
  const tickColor = dark ? '#52525b' : '#a1a1aa'
  const hubBg = dark ? '#18181b' : '#ffffff'
  const textColor = dark ? '#f4f4f5' : '#18181b'
  const mutedColor = dark ? '#a1a1aa' : '#52525b'

  const ticks = [0, 25, 50, 75, 100]

  return (
    <div className="flex flex-col items-center">
      <svg
        viewBox="0 0 240 148"
        className="w-full max-w-[300px] overflow-visible"
        role="img"
        aria-label={`${primaryLabel}: ${clamped.toFixed(1)} percent. ${subLabel}`}
      >
        {/* Tick marks and scale labels */}
        {ticks.map((t) => {
          const rad = (Math.PI * (180 - (t / 100) * 180)) / 180
          const x1 = cx + (radius + 11) * Math.cos(rad)
          const y1 = cy - (radius + 11) * Math.sin(rad)
          const x2 = cx + (radius + 17) * Math.cos(rad)
          const y2 = cy - (radius + 17) * Math.sin(rad)
          const lx = cx + (radius + 27) * Math.cos(rad)
          const ly = cy - (radius + 27) * Math.sin(rad)
          return (
            <g key={t}>
              <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={tickColor} strokeWidth={1.5} strokeLinecap="round" />
              <text
                x={lx}
                y={ly + 3}
                textAnchor="middle"
                fontSize="9.5"
                fill={mutedColor}
                fontFamily="JetBrains Mono, ui-monospace, monospace"
              >
                {t}
              </text>
            </g>
          )
        })}

        {/* Background arc track */}
        <path
          d={`M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}`}
          fill="none"
          stroke={trackColor}
          strokeWidth={14}
          strokeLinecap="round"
        />

        {/* Animated value arc */}
        <path
          d={`M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}`}
          fill="none"
          stroke={strokeColor}
          strokeWidth={14}
          strokeLinecap="round"
          strokeDasharray={arcLen}
          strokeDashoffset={dashOffset}
          style={{ transition: 'stroke-dashoffset 650ms cubic-bezier(0.22, 1, 0.36, 1), stroke 250ms ease' }}
        />

        {/* Rotating needle */}
        <g
          transform={`rotate(${needleAngle} ${cx} ${cy})`}
          style={{ transition: 'transform 650ms cubic-bezier(0.22, 1, 0.36, 1)' }}
        >
          <polygon
            points={`${cx - 2.6},${cy} ${cx},${cy - radius + 16} ${cx + 2.6},${cy}`}
            fill={textColor}
          />
        </g>

        {/* Center pivot cap */}
        <circle cx={cx} cy={cy} r={8.5} fill={hubBg} stroke={textColor} strokeWidth={2.5} />
        <circle cx={cx} cy={cy} r={2.5} fill={strokeColor} />

        {/* Subtle baseline percentage caption */}
        <text
          x={cx}
          y={cy + 27}
          textAnchor="middle"
          fontSize="11"
          fill={mutedColor}
          fontFamily="JetBrains Mono, ui-monospace, monospace"
        >
          {subLabel}
        </text>
      </svg>

      {/* Primary readout */}
      <div className="text-center -mt-1">
        <div
          className="text-[36px] font-semibold tracking-[-0.03em] leading-none tabular-nums"
          style={{ color: textColor }}
        >
          {clamped.toFixed(1)}
          <span className="text-[20px] font-medium ml-0.5" style={{ color: mutedColor }}>
            %
          </span>
        </div>
        <div className="text-[13.5px] font-semibold mt-2" style={{ color: textColor }}>
          {primaryLabel}
        </div>
        {caption && (
          <div className="text-[11.5px] font-mono-code mt-1 tabular-nums" style={{ color: mutedColor }}>
            {caption}
          </div>
        )}
      </div>
    </div>
  )
}

export const PredictPanel: React.FC<PredictPanelProps> = ({ experiment, dark }) => {
  const [columns, setColumns] = useState<ColumnProfile[]>([])
  const [values, setValues] = useState<Record<string, string>>({})
  const [totalRows, setTotalRows] = useState(0)
  const [actualHint, setActualHint] = useState<string | null>(null)
  const [result, setResult] = useState<PredictResponse | null>(null)
  const [sessionRuns, setSessionRuns] = useState<SessionRun[]>([])
  const [autoLive, setAutoLive] = useState(false)
  const [loading, setLoading] = useState(false)
  const [sampling, setSampling] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const reqSeqRef = useRef(0)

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
      } else if (
        col.inferred_type === 'numeric' &&
        col.numeric_stats?.median !== null &&
        col.numeric_stats?.median !== undefined
      ) {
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
    setResult(null)
    setActualHint(null)
    setSessionRuns([])
    setAutoLive(false)
    api
      .getDataset(experiment.dataset_id)
      .then((prof) => {
        if (!active) return
        setColumns(prof.columns)
        setTotalRows(prof.row_count)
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
  const targetStats = colMap.get(experiment.config.target_column)?.numeric_stats ?? null

  function computeGaugeProps(res: PredictResponse): {
    percent: number | null
    primaryLabel: string
    subLabel: string
    caption?: string
  } {
    if (res.task_type === 'classification') {
      const top = res.probabilities.find((p) => p.label === String(res.prediction)) ?? res.probabilities[0]
      if (!top) {
        return {
          percent: null,
          primaryLabel: `Predicted ${res.target_column}: ${res.prediction}`,
          subLabel: 'Class probability unavailable for this model',
        }
      }
      return {
        percent: top.probability * 100,
        primaryLabel: `Predicted ${res.target_column}: ${res.prediction}`,
        subLabel: 'model confidence',
        caption: `Selected model: ${res.selected_model_name ?? 'best CV'}`,
      }
    }
    // Regression: honest relative percentile position within observed target range
    const numVal = Number(res.prediction)
    const minV = targetStats?.min
    const maxV = targetStats?.max
    if (minV !== null && minV !== undefined && maxV !== null && maxV !== undefined && maxV > minV) {
      const pct = ((numVal - minV) / (maxV - minV)) * 100
      return {
        percent: pct,
        primaryLabel: `Predicted ${res.target_column}: ${formatMetric(numVal, 2)}`,
        subLabel: 'position in target range',
        caption: holdoutRmse !== null
          ? `Observed ${formatMetric(minV, 1)}–${formatMetric(maxV, 1)} · ±RMSE ${formatMetric(holdoutRmse, 1)}`
          : `Observed ${formatMetric(minV, 1)}–${formatMetric(maxV, 1)}`,
      }
    }
    return {
      percent: null,
      primaryLabel: `Predicted ${res.target_column}: ${formatMetric(numVal, 2)}`,
      subLabel: 'Regression estimate',
    }
  }

  async function handleLoadRealRow() {
    setSampling(true)
    setError(null)
    try {
      const offset = totalRows > 1 ? Math.floor(Math.random() * totalRows) : 0
      const prev = await api.getPreview(experiment.dataset_id, offset, 1)
      const row = prev.rows[0]
      if (!row) return
      const next: Record<string, string> = {}
      for (const f of features) {
        const v = row[f]
        next[f] = v === null || v === undefined ? '' : String(v)
      }
      setValues(next)
      const tgt = row[experiment.config.target_column]
      setActualHint(tgt === null || tgt === undefined ? null : String(tgt))
      setResult(null)
    } catch {
      setError('Could not sample a row from the uploaded dataset.')
    } finally {
      setSampling(false)
    }
  }

  async function executePredict(
    currentValues: Record<string, string>,
    currentActualHint: string | null,
    recordHistory: boolean,
  ) {
    const seq = ++reqSeqRef.current
    setLoading(true)
    setError(null)
    try {
      const res = await api.predictRow(experiment.experiment_id, currentValues)
      if (seq !== reqSeqRef.current) return
      setResult(res)
      if (recordHistory) {
        const gp = computeGaugeProps(res)
        const sampleInputs: Record<string, string> = {}
        for (const f of features.slice(0, 4)) sampleInputs[f] = currentValues[f] || 'null'
        setSessionRuns((prev) =>
          [
            {
              prediction: res.prediction,
              pctLabel: gp.percent !== null ? `${Math.max(0, Math.min(100, gp.percent)).toFixed(1)}%` : '—',
              actualHint: currentActualHint,
              sampleInputs,
            },
            ...prev,
          ].slice(0, 8),
        )
      }
    } catch (err) {
      if (seq !== reqSeqRef.current) return
      setError(err instanceof ApiError ? err.message : 'Prediction failed.')
    } finally {
      if (seq === reqSeqRef.current) setLoading(false)
    }
  }

  // Once started with one click, automatically re-predict on every input change (debounced).
  useEffect(() => {
    if (!autoLive || experiment.status !== 'COMPLETED' || features.length === 0) return
    const timer = setTimeout(() => {
      void executePredict(values, actualHint, false)
    }, 250)
    return () => clearTimeout(timer)
  }, [autoLive, values, actualHint, experiment.experiment_id, experiment.status])

  async function handlePredict(e: React.FormEvent) {
    e.preventDefault()
    setAutoLive(true)
    await executePredict(values, actualHint, true)
  }

  const gauge = result ? computeGaugeProps(result) : null

  return (
    <div className="space-y-4">
      <SectionHeader
        title="Try live prediction"
        subtitle={`Enter your own values to run the saved fitted pipeline (${experiment.selected_model_name ?? 'selected model'}). Blank fields test fold-fitted imputation; new categories are handled safely.`}
        action={
          <div className="flex flex-wrap gap-2">
            <Button size="sm" variant="secondary" disabled={sampling} onClick={() => void handleLoadRealRow()}>
              <Shuffle size={13} /> {sampling ? 'Loading…' : 'Load real row'}
            </Button>
            <Button
              size="sm"
              variant="secondary"
              onClick={() => {
                setValues(buildDefaults(columns))
                setActualHint(null)
                setResult(null)
                setError(null)
              }}
            >
              <RotateCcw size={13} /> Fill medians / modes
            </Button>
            <Button
              size="sm"
              variant="ghost"
              onClick={() => {
                const blank: Record<string, string> = {}
                for (const f of features) blank[f] = ''
                setValues(blank)
                setActualHint(null)
                setResult(null)
              }}
            >
              <Trash2 size={13} /> Clear
            </Button>
          </div>
        }
      />

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
        <Panel className="xl:col-span-7 p-5">
          <form onSubmit={(e) => void handlePredict(e)} className="space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
              {features.map((name) => {
                const col = colMap.get(name)
                const isNum = col?.inferred_type === 'numeric'
                const hasShortCat = !isNum && col && col.top_values.length > 0 && col.unique_count <= 20
                const numHint =
                  isNum && col?.numeric_stats
                    ? `range ${col.numeric_stats.min ?? '?'}–${col.numeric_stats.max ?? '?'} · med ${col.numeric_stats.median ?? '?'}`
                    : undefined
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
                      placeholder={isNum ? 'number (blank = impute)' : 'value (blank = impute)'}
                      onChange={(e) => {
                        setActualHint(null)
                        setValues((prev) => ({ ...prev, [name]: e.target.value }))
                      }}
                      className="w-full rounded-md border px-3 py-1.5 text-[13px] tabular-nums"
                      style={{
                        backgroundColor: 'var(--surface-subtle)',
                        borderColor: 'var(--border)',
                        color: 'var(--text)',
                      }}
                    />
                    {numHint && (
                      <span className="block text-[11px] mt-0.5 tabular-nums" style={{ color: 'var(--text-muted)' }}>
                        {numHint}
                      </span>
                    )}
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
                <Sparkles size={14} />
                {autoLive
                  ? loading
                    ? 'Updating…'
                    : 'Save snapshot'
                  : loading
                    ? 'Starting…'
                    : `Start live prediction (${experiment.config.target_column})`}
              </Button>
              {autoLive && (
                <>
                  <Badge tone="success">Live auto-predict ON</Badge>
                  <Button size="sm" variant="ghost" type="button" onClick={() => setAutoLive(false)}>
                    Pause
                  </Button>
                </>
              )}
              {actualHint !== null && (
                <Badge tone="neutral" mono>
                  Actual row value: {actualHint}
                </Badge>
              )}
            </div>
          </form>
        </Panel>

        <Panel className="xl:col-span-5 p-6 space-y-5">
          <div className="flex items-center justify-between">
            <h3 className="text-[14px] font-semibold" style={{ color: 'var(--text)' }}>
              Prediction gauge
            </h3>
            <Badge tone="accent">{experiment.config.task_type}</Badge>
          </div>

          {!result || !gauge ? (
            <div className="flex flex-col items-center py-4 opacity-55">
              <SpeedometerGauge
                percent={0}
                primaryLabel="Awaiting input"
                subLabel="enter values & predict"
                dark={dark}
              />
            </div>
          ) : (
            <div className="space-y-5 animate-view-enter">
              {gauge.percent !== null ? (
                <SpeedometerGauge
                  percent={gauge.percent}
                  primaryLabel={gauge.primaryLabel}
                  subLabel={gauge.subLabel}
                  caption={gauge.caption}
                  dark={dark}
                />
              ) : (
                <div className="text-center py-6">
                  <div className="text-[28px] font-semibold tabular-nums" style={{ color: 'var(--text)' }}>
                    {typeof result.prediction === 'number'
                      ? formatMetric(result.prediction, 2)
                      : result.prediction}
                  </div>
                  <div className="text-[12.5px] mt-1" style={{ color: 'var(--text-muted)' }}>
                    {gauge.subLabel}
                  </div>
                </div>
              )}

              {actualHint !== null && (
                <div
                  className="text-center rounded-md border px-3 py-2 text-[12px] font-mono-code"
                  style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text-secondary)' }}
                >
                  Actual value in sampled row: <strong style={{ color: 'var(--text)' }}>{actualHint}</strong>
                </div>
              )}

              {result.probabilities.length > 0 && (
                <div className="space-y-2.5 pt-3 border-t" style={{ borderColor: 'var(--border)' }}>
                  <div className="text-[11.5px] font-medium uppercase tracking-[0.04em]" style={{ color: 'var(--text-muted)' }}>
                    Class probability breakdown
                  </div>
                  {result.probabilities.map((p, idx) => {
                    const pct = p.probability * 100
                    const isTop = idx === 0
                    return (
                      <div key={p.label} className="space-y-1 text-[12px]">
                        <div className="flex justify-between tabular-nums">
                          <span className="font-mono-code font-medium" style={{ color: isTop ? 'var(--text)' : 'var(--text-secondary)' }}>
                            {p.label}
                          </span>
                          <span className="font-mono-code" style={{ color: isTop ? 'var(--text)' : 'var(--text-muted)' }}>
                            {pct.toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-2 rounded-full overflow-hidden" style={{ backgroundColor: 'var(--surface-subtle)' }}>
                          <div
                            className="h-full rounded-full"
                            style={{
                              width: `${pct}%`,
                              backgroundColor: isTop ? (pct >= 70 ? '#22c55e' : pct >= 40 ? '#3b82f6' : '#eab308') : (dark ? '#3f3f46' : '#a1a1aa'),
                              transition: 'width 500ms cubic-bezier(0.22, 1, 0.36, 1)',
                            }}
                          />
                        </div>
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          )}
        </Panel>
      </div>

      {sessionRuns.length > 0 && (
        <Panel className="overflow-hidden">
          <div className="px-4 py-2.5 border-b text-[12.5px] font-semibold" style={{ borderColor: 'var(--border)', color: 'var(--text)' }}>
            Recent manual tests (this session)
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-[12px] tabular-nums">
              <thead>
                <tr style={{ backgroundColor: 'var(--surface-subtle)' }}>
                  <th className="px-3 py-2 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Predicted</th>
                  <th className="px-3 py-2 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Percentage</th>
                  <th className="px-3 py-2 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Actual</th>
                  {features.slice(0, 4).map((f) => (
                    <th key={f} className="px-3 py-2 border-b font-mono-code font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>
                      {f}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {sessionRuns.map((run, idx) => (
                  <tr key={idx} className="border-b last:border-b-0" style={{ borderColor: 'var(--border)' }}>
                    <td className="px-3 py-2 font-semibold" style={{ color: 'var(--text)' }}>
                      {typeof run.prediction === 'number' ? formatMetric(run.prediction, 2) : run.prediction}
                    </td>
                    <td className="px-3 py-2 font-mono-code" style={{ color: 'var(--text-secondary)' }}>{run.pctLabel}</td>
                    <td className="px-3 py-2 font-mono-code" style={{ color: 'var(--text-muted)' }}>{run.actualHint ?? '—'}</td>
                    {features.slice(0, 4).map((f) => (
                      <td key={f} className="px-3 py-2 font-mono-code" style={{ color: 'var(--text-secondary)' }}>
                        {run.sampleInputs[f]}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}
    </div>
  )
}
