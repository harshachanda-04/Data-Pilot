import React, { useEffect, useMemo, useState } from 'react'
import { PlotlyChart } from '../../components/PlotlyChart'
import { AlertBox, Badge, Panel, StatCard } from '../../components/ui'
import { api, formatMetric } from '../../lib/api'
import type { AutoEdaResponse, DatasetProfile } from '../../types/api'

interface AutoEdaViewProps {
  profile: DatasetProfile
  dark: boolean
}

export const AutoEdaView: React.FC<AutoEdaViewProps> = ({ profile, dark }) => {
  const [eda, setEda] = useState<AutoEdaResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [corrMethod, setCorrMethod] = useState<'pearson' | 'spearman'>('pearson')

  useEffect(() => {
    let active = true
    setLoading(true)
    setError(null)
    api
      .getDatasetEda(profile.dataset_id)
      .then((res) => {
        if (active) setEda(res)
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : 'Could not compute automated EDA.')
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [profile.dataset_id])

  const activeCorr = eda?.correlations[corrMethod]
  const accent = dark ? '#3b82f6' : '#2563eb'
  const warnColor = dark ? '#f59e0b' : '#b45309'

  const missingBar = useMemo(() => {
    if (!eda) return null
    const withMiss = eda.missing_analysis.columns.filter((c) => c.missing_count > 0)
    if (!withMiss.length) return null
    const rev = [...withMiss].reverse()
    return {
      data: [
        {
          type: 'bar',
          orientation: 'h',
          y: rev.map((c) => c.column),
          x: rev.map((c) => c.missing_pct),
          marker: { color: warnColor },
          hovertemplate: '%{y}: %{x:.2f}% missing<extra></extra>',
        },
      ],
      layout: {
        title: { text: 'Missing values by column (%)', font: { size: 13 } },
        margin: { l: 140, r: 20, t: 36, b: 36 },
        xaxis: { title: '% missing' },
      },
    }
  }, [eda, warnColor])

  const missingHeatmap = useMemo(() => {
    const mm = eda?.missing_analysis.matrix
    if (!mm) return null
    return {
      data: [
        {
          type: 'heatmap',
          z: mm.matrix,
          x: mm.columns,
          y: mm.row_indices.map((i) => `row ${i}`),
          showscale: false,
          colorscale: dark
            ? [
                [0, '#18181b'],
                [1, '#f59e0b'],
              ]
            : [
                [0, '#f4f4f5'],
                [1, '#d97706'],
              ],
          hovertemplate: '%{x} · %{y}: %{z}<extra></extra>',
        },
      ],
      layout: {
        title: { text: 'Missingness pattern (sampled rows, yellow = missing)', font: { size: 13 } },
        margin: { l: 64, r: 20, t: 36, b: 64 },
      },
    }
  }, [eda, dark])

  const outlierBar = useMemo(() => {
    if (!eda) return null
    const active = eda.outliers.filter((o) => o.iqr_count > 0 || o.zscore_count > 0)
    if (!active.length) return null
    const rev = [...active].reverse()
    return {
      data: [
        {
          type: 'bar',
          orientation: 'h',
          name: 'IQR (%)',
          y: rev.map((o) => o.column),
          x: rev.map((o) => o.iqr_pct),
          marker: { color: accent },
        },
        {
          type: 'bar',
          orientation: 'h',
          name: 'Z-score > 3 (%)',
          y: rev.map((o) => o.column),
          x: rev.map((o) => o.zscore_pct),
          marker: { color: warnColor },
        },
      ],
      layout: {
        barmode: 'group',
        title: { text: 'Detected outliers per numeric column (%)', font: { size: 13 } },
        margin: { l: 140, r: 20, t: 36, b: 36 },
        xaxis: { title: '% of non-null rows' },
      },
    }
  }, [eda, accent, warnColor])

  const corrHeatmap = useMemo(() => {
    if (!activeCorr || activeCorr.columns.length < 2) return null
    return {
      data: [
        {
          type: 'heatmap',
          z: activeCorr.matrix,
          x: activeCorr.columns,
          y: activeCorr.columns,
          zmin: -1,
          zmax: 1,
          colorscale: 'RdBu',
          reversescale: true,
          text: activeCorr.matrix.map((row) => row.map((v) => (v === null ? '' : v.toFixed(2)))),
          texttemplate: '%{text}',
          textfont: { size: 11 },
        },
      ],
      layout: {
        title: { text: `${corrMethod === 'pearson' ? 'Pearson' : 'Spearman'} correlation matrix`, font: { size: 13 } },
        margin: { l: 110, r: 20, t: 36, b: 80 },
        yaxis: { autorange: 'reversed' },
      },
    }
  }, [activeCorr, corrMethod])

  if (loading) {
    return (
      <Panel className="p-8 text-center text-[13px]">
        <span style={{ color: 'var(--text-muted)' }}>Running automated EDA (Pandas, NumPy, SciPy)…</span>
      </Panel>
    )
  }

  if (error || !eda) {
    return <AlertBox tone="error" title="Automated EDA failed">{error || 'No EDA output.'}</AlertBox>
  }

  const q = eda.quality_score
  const gradeTone = q.grade === 'A' ? 'success' : q.grade === 'B' ? 'accent' : q.grade === 'C' ? 'warning' : 'error'

  return (
    <div className="space-y-5">
      {/* Quality Score overview */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <Panel className="lg:col-span-4 p-5 flex flex-col justify-between gap-3">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="text-[12px] font-medium" style={{ color: 'var(--text-muted)' }}>
                Dataset quality score
              </div>
              <div className="text-[36px] font-bold tracking-tight tabular-nums leading-tight" style={{ color: 'var(--text)' }}>
                {q.overall}
                <span className="text-[16px] font-normal ml-1" style={{ color: 'var(--text-muted)' }}>/ 100</span>
              </div>
            </div>
            <Badge tone={gradeTone}>Grade {q.grade}</Badge>
          </div>
          {q.deductions.length > 0 ? (
            <ul className="list-disc pl-4 text-[12px] space-y-0.5" style={{ color: 'var(--text-secondary)' }}>
              {q.deductions.map((d, i) => (
                <li key={i}>{d}</li>
              ))}
            </ul>
          ) : (
            <div className="text-[12px]" style={{ color: 'var(--success)' }}>
              No major data quality issues detected.
            </div>
          )}
        </Panel>

        <Panel className="lg:col-span-8 p-5 space-y-3">
          <div className="text-[14px] font-semibold" style={{ color: 'var(--text)' }}>
            Score breakdown (transparent formula)
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {q.breakdown.map((b) => (
              <div key={b.label} className="space-y-1">
                <div className="flex items-center justify-between text-[12.5px] tabular-nums">
                  <span style={{ color: 'var(--text-secondary)' }}>
                    {b.label} <span style={{ color: 'var(--text-muted)' }}>({Math.round(b.weight * 100)}%)</span>
                  </span>
                  <span className="font-semibold font-mono-code" style={{ color: 'var(--text)' }}>{b.score}</span>
                </div>
                <div className="h-2 rounded-full overflow-hidden" style={{ backgroundColor: 'var(--border)' }}>
                  <div
                    className="h-full rounded-full"
                    style={{
                      width: `${Math.max(0, Math.min(100, b.score))}%`,
                      backgroundColor: b.score >= 85 ? 'var(--success)' : b.score >= 65 ? 'var(--accent)' : 'var(--warning)',
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-2">
            <StatCard label="Rows" value={eda.row_count.toLocaleString()} />
            <StatCard label="Numeric cols" value={String(eda.numeric_count)} />
            <StatCard label="Categorical cols" value={String(eda.categorical_count)} />
            <StatCard label="Missing cells" value={`${eda.missing_analysis.missing_pct}%`} />
          </div>
        </Panel>
      </div>

      {/* Automatic chart recommendations */}
      {eda.recommendations.length > 0 && (
        <div className="space-y-3">
          <h3 className="text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>
            Recommended charts ({eda.recommendations.length})
          </h3>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {eda.recommendations.map((rec) => {
              const chartData =
                rec.kind === 'scatter'
                  ? [{ type: 'scatter', mode: 'markers', x: rec.x, y: rec.y, marker: { color: accent, size: 5, opacity: 0.7 } }]
                  : rec.kind === 'box'
                    ? [{ type: 'box', y: rec.y, name: rec.y_label, marker: { color: accent }, boxpoints: 'outliers' }]
                    : [{ type: 'bar', x: rec.x, y: rec.y, marker: { color: accent } }]
              return (
                <Panel key={rec.id} className="p-4 space-y-2">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="text-[13.5px] font-semibold" style={{ color: 'var(--text)' }}>{rec.title}</div>
                      <div className="text-[12px]" style={{ color: 'var(--text-muted)' }}>{rec.reason}</div>
                    </div>
                    <Badge>{rec.kind}</Badge>
                  </div>
                  <PlotlyChart
                    data={chartData}
                    layout={{
                      margin: { l: 50, r: 16, t: 16, b: 46 },
                      xaxis: { title: rec.x_label },
                      yaxis: { title: rec.y_label },
                      showlegend: false,
                    }}
                    height={230}
                    dark={dark}
                    ariaLabel={rec.title}
                  />
                </Panel>
              )
            })}
          </div>
        </div>
      )}

      {/* Missing-value visualization */}
      {missingBar && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <Panel className="p-4">
            <PlotlyChart data={missingBar.data} layout={missingBar.layout} height={260} dark={dark} ariaLabel="Missing values by column" />
          </Panel>
          {missingHeatmap && (
            <Panel className="p-4">
              <PlotlyChart data={missingHeatmap.data} layout={missingHeatmap.layout} height={260} dark={dark} ariaLabel="Missingness pattern matrix" />
            </Panel>
          )}
        </div>
      )}

      {/* Correlation analysis (Pearson + Spearman toggle) */}
      {corrHeatmap && (
        <Panel className="p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>
                Correlation analysis
              </h3>
              <p className="text-[12px]" style={{ color: 'var(--text-muted)' }}>
                Compare linear (Pearson) vs monotonic rank (Spearman via SciPy) correlations.
              </p>
            </div>
            <div className="inline-flex rounded-md border p-0.5 text-[12px]" style={{ borderColor: 'var(--border)', backgroundColor: 'var(--surface-subtle)' }}>
              {(['pearson', 'spearman'] as const).map((m) => (
                <button
                  key={m}
                  onClick={() => setCorrMethod(m)}
                  className="px-3 py-1 rounded font-medium capitalize cursor-pointer"
                  style={{
                    backgroundColor: corrMethod === m ? 'var(--surface)' : 'transparent',
                    color: corrMethod === m ? 'var(--text)' : 'var(--text-muted)',
                  }}
                >
                  {m}
                </button>
              ))}
            </div>
          </div>
          <PlotlyChart data={corrHeatmap.data} layout={corrHeatmap.layout} height={360} dark={dark} ariaLabel={`${corrMethod} correlation heatmap`} />
          {activeCorr && activeCorr.strong_pairs.length > 0 && (
            <div className="flex flex-wrap gap-1.5 pt-1">
              {activeCorr.strong_pairs.slice(0, 8).map((p) => (
                <Badge key={`${p.col_a}-${p.col_b}`} tone={Math.abs(p.r) >= 0.7 ? 'warning' : 'neutral'} mono>
                  {p.col_a} ↔ {p.col_b}: {p.r}
                </Badge>
              ))}
            </div>
          )}
        </Panel>
      )}

      {/* Outlier chart + table */}
      {outlierBar && (
        <Panel className="p-4 space-y-3">
          <PlotlyChart data={outlierBar.data} layout={outlierBar.layout} height={260} dark={dark} ariaLabel="Outliers per numeric column" />
        </Panel>
      )}

      {/* Distributions & normality table */}
      {eda.distributions.length > 0 && (
        <Panel className="overflow-hidden">
          <div className="px-4 py-3 border-b" style={{ borderColor: 'var(--border)' }}>
            <h3 className="text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>
              Distribution, normality & outlier summary
            </h3>
            <p className="text-[12px]" style={{ color: 'var(--text-muted)' }}>
              Computed with SciPy (`skew`, `kurtosis`, `Shapiro-Wilk` / `D'Agostino-Pearson`, `zscore`).
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-[12px] tabular-nums">
              <thead>
                <tr style={{ backgroundColor: 'var(--surface-subtle)' }}>
                  {['Column', 'Mean / Med', 'Std', 'Skew', 'Kurtosis', 'Normality (p)', 'IQR outliers', 'Z>3'].map((h) => (
                    <th key={h} className="px-3 py-2 border-b font-medium whitespace-nowrap" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {eda.distributions.map((d) => {
                  const out = eda.outliers.find((o) => o.column === d.column)
                  return (
                    <tr key={d.column} className="border-b last:border-b-0" style={{ borderColor: 'var(--border)' }}>
                      <td className="px-3 py-2 font-mono-code font-medium" style={{ color: 'var(--text)' }}>{d.column}</td>
                      <td className="px-3 py-2">{formatMetric(d.mean, 2)} / {formatMetric(d.median, 2)}</td>
                      <td className="px-3 py-2">{formatMetric(d.std, 2)}</td>
                      <td className="px-3 py-2">
                        <Badge tone={Math.abs(d.skewness ?? 0) >= 1 ? 'warning' : 'neutral'}>
                          {formatMetric(d.skewness, 2)}
                        </Badge>
                      </td>
                      <td className="px-3 py-2">{formatMetric(d.kurtosis, 2)}</td>
                      <td className="px-3 py-2" title={d.normality_test}>
                        {d.normality_p !== null ? (
                          <span style={{ color: d.looks_normal ? 'var(--success)' : 'var(--text-secondary)' }}>
                            {d.normality_p.toFixed(4)} {d.looks_normal ? '(normal)' : '(non-normal)'}
                          </span>
                        ) : 'n/a'}
                      </td>
                      <td className="px-3 py-2">
                        {out ? `${out.iqr_count} (${out.iqr_pct}%)` : '0'}
                      </td>
                      <td className="px-3 py-2">
                        {out ? `${out.zscore_count} (${out.zscore_pct}%)` : '0'}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Panel>
      )}
    </div>
  )
}
