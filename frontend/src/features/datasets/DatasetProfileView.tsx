import React, { useEffect, useMemo, useState } from 'react'
import { AlertTriangle, ArrowUpDown, ChevronLeft, ChevronRight, Info, Search } from 'lucide-react'
import { PlotlyChart } from '../../components/PlotlyChart'
import { AlertBox, Badge, Button, Panel, SectionHeader, StatCard } from '../../components/ui'
import { api, formatBytes } from '../../lib/api'
import type { ColumnProfile, CorrelationResponse, DatasetLineageResponse, DatasetProfile, PreviewResponse } from '../../types/api'

interface DatasetProfileViewProps {
  profile: DatasetProfile
  section: 'overview' | 'preview' | 'quality' | 'statistics' | 'correlations'
  dark: boolean
  onGoToPreparation: () => void
  onGoToExperiment: () => void
}

export const DatasetProfileView: React.FC<DatasetProfileViewProps> = ({
  profile,
  section,
  dark,
  onGoToPreparation,
  onGoToExperiment,
}) => {
  const [search, setSearch] = useState('')
  const [sortKey, setSortKey] = useState<'name' | 'type' | 'missing' | 'unique'>('name')
  const [sortAsc, setSortAsc] = useState(true)
  const [selectedColName, setSelectedColName] = useState<string>(profile.columns[0]?.name ?? '')
  const [preview, setPreview] = useState<PreviewResponse | null>(null)
  const [correlations, setCorrelations] = useState<CorrelationResponse | null>(null)
  const [lineage, setLineage] = useState<DatasetLineageResponse | null>(null)
  const [offset, setOffset] = useState(0)
  const [loadingPreview, setLoadingPreview] = useState(false)
  const limit = 20

  useEffect(() => {
    setSelectedColName(profile.columns[0]?.name ?? '')
    setOffset(0)
    setCorrelations(null)
    api.getDatasetLineage(profile.dataset_id).then(setLineage).catch(() => setLineage(null))
  }, [profile.dataset_id])

  useEffect(() => {
    if (section !== 'correlations') return
    let active = true
    api.getCorrelations(profile.dataset_id).then((res) => {
      if (active) setCorrelations(res)
    }).catch(() => {})
    return () => {
      active = false
    }
  }, [profile.dataset_id, section])

  useEffect(() => {
    if (section !== 'preview' && section !== 'overview') return
    let active = true
    setLoadingPreview(true)
    api
      .getPreview(profile.dataset_id, offset, limit)
      .then((res) => {
        if (active) setPreview(res)
      })
      .finally(() => {
        if (active) setLoadingPreview(false)
      })
    return () => {
      active = false
    }
  }, [profile.dataset_id, offset, section])

  function toggleSort(key: 'name' | 'type' | 'missing' | 'unique') {
    if (sortKey === key) setSortAsc((a) => !a)
    else {
      setSortKey(key)
      setSortAsc(key === 'name' || key === 'type')
    }
  }

  const filteredColumns = useMemo(() => {
    const q = search.trim().toLowerCase()
    const base = q
      ? profile.columns.filter(
          (c) => c.name.toLowerCase().includes(q) || c.inferred_type.toLowerCase().includes(q),
        )
      : [...profile.columns]
    const dir = sortAsc ? 1 : -1
    base.sort((a, b) => {
      if (sortKey === 'missing') return (a.missing_percent - b.missing_percent) * dir
      if (sortKey === 'unique') return (a.unique_count - b.unique_count) * dir
      if (sortKey === 'type') return a.inferred_type.localeCompare(b.inferred_type) * dir
      return a.name.localeCompare(b.name) * dir
    })
    return base
  }, [profile.columns, search, sortKey, sortAsc])

  const selectedCol: ColumnProfile | undefined =
    profile.columns.find((c) => c.name === selectedColName) ?? profile.columns[0]

  const totalCells = profile.row_count * profile.column_count

  const distributionChart = useMemo(() => {
    if (!selectedCol) return null
    const accent = dark ? '#3b82f6' : '#2563eb'
    if (selectedCol.histogram.length > 0) {
      return {
        data: [
          {
            type: 'bar',
            x: selectedCol.histogram.map((b) => b.label),
            y: selectedCol.histogram.map((b) => b.count),
            marker: { color: accent },
            hovertemplate: '%{x}<br>Count: %{y}<extra></extra>',
          },
        ],
        layout: {
          title: { text: `${selectedCol.name} distribution`, font: { size: 13 } },
          xaxis: { title: 'Range', automargin: true },
          yaxis: { title: 'Rows' },
          bargap: 0.08,
        },
      }
    }
    if (selectedCol.top_values.length > 0) {
      const items = [...selectedCol.top_values].reverse()
      return {
        data: [
          {
            type: 'bar',
            orientation: 'h',
            x: items.map((v) => v.count),
            y: items.map((v) => v.value),
            marker: { color: accent },
            hovertemplate: '%{y}: %{x} rows<extra></extra>',
          },
        ],
        layout: {
          title: { text: `Top values for ${selectedCol.name}`, font: { size: 13 } },
          margin: { l: 110, r: 20, t: 34, b: 36 },
          xaxis: { title: 'Count' },
        },
      }
    }
    return null
  }, [selectedCol, dark])

  if (section === 'preview') {
    const total = preview?.total_rows ?? profile.row_count
    const pageStart = total === 0 ? 0 : offset + 1
    const pageEnd = Math.min(offset + limit, total)
    return (
      <div className="space-y-4">
        <SectionHeader
          title="Data preview"
          subtitle={`Showing rows ${pageStart}–${pageEnd} of ${total.toLocaleString()} (read-only view of raw uploaded file).`}
          action={
            <div className="flex items-center gap-2">
              <Button
                size="sm"
                disabled={offset === 0 || loadingPreview}
                onClick={() => setOffset(Math.max(0, offset - limit))}
              >
                <ChevronLeft size={14} /> Prev
              </Button>
              <Button
                size="sm"
                disabled={offset + limit >= total || loadingPreview}
                onClick={() => setOffset(offset + limit)}
              >
                Next <ChevronRight size={14} />
              </Button>
            </div>
          }
        />

        <Panel className="overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-[12.5px] tabular-nums">
              <thead>
                <tr style={{ backgroundColor: 'var(--surface-subtle)' }}>
                  <th
                    className="px-3 py-2.5 font-medium border-b sticky left-0 z-10"
                    style={{
                      color: 'var(--text-muted)',
                      borderColor: 'var(--border)',
                      backgroundColor: 'var(--surface-subtle)',
                    }}
                  >
                    #
                  </th>
                  {(preview?.columns ?? profile.columns.map((c) => c.name)).map((col) => (
                    <th
                      key={col}
                      className="px-3 py-2.5 font-mono-code font-medium border-b whitespace-nowrap"
                      style={{ color: 'var(--text)', borderColor: 'var(--border)' }}
                    >
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {loadingPreview && !preview ? (
                  <tr>
                    <td className="px-4 py-6" colSpan={profile.column_count + 1} style={{ color: 'var(--text-muted)' }}>
                      Loading preview rows…
                    </td>
                  </tr>
                ) : (
                  (preview?.rows ?? []).map((row, idx) => (
                    <tr
                      key={offset + idx}
                      className="border-b last:border-b-0"
                      style={{ borderColor: 'var(--border)' }}
                    >
                      <td
                        className="px-3 py-2 font-mono-code sticky left-0"
                        style={{ color: 'var(--text-muted)', backgroundColor: 'var(--surface)' }}
                      >
                        {offset + idx + 1}
                      </td>
                      {(preview?.columns ?? []).map((col) => {
                        const val = row[col]
                        const isNull = val === null || val === undefined || val === ''
                        return (
                          <td
                            key={col}
                            className="px-3 py-2 whitespace-nowrap max-w-[240px] truncate"
                            style={{ color: isNull ? 'var(--warning)' : 'var(--text-secondary)' }}
                            title={isNull ? 'Missing value' : String(val)}
                          >
                            {isNull ? <span className="font-mono-code text-[11px]">null</span> : String(val)}
                          </td>
                        )
                      })}
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </Panel>
      </div>
    )
  }

  if (section === 'quality') {
    const missingCols = profile.columns.filter((c) => c.missing_count > 0)
    const missingChart = missingCols.length
      ? {
          data: [
            {
              type: 'bar',
              x: missingCols.map((c) => c.name),
              y: missingCols.map((c) => c.missing_percent),
              marker: { color: dark ? '#f59e0b' : '#d97706' },
              hovertemplate: '%{x}: %{y}% missing<extra></extra>',
            },
          ],
          layout: {
            title: { text: 'Missing values by column (%)', font: { size: 13 } },
            yaxis: { title: 'Missing %', range: [0, Math.max(10, ...missingCols.map((c) => c.missing_percent)) * 1.15] },
            xaxis: { automargin: true },
          },
        }
      : null

    return (
      <div className="space-y-5">
        <SectionHeader
          title="Data quality"
          subtitle="Advisory checks only — DataPilot AI never deletes or modifies columns automatically."
          action={
            <Button variant="primary" size="sm" onClick={onGoToPreparation}>
              Review in Preparation
            </Button>
          }
        />

        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
          <StatCard label="Total warnings" value={profile.warnings.length} />
          <StatCard
            label="Missing cells"
            value={profile.missing_cells.toLocaleString()}
            detail={`${profile.missing_percent}% of ${totalCells.toLocaleString()} cells`}
          />
          <StatCard
            label="Duplicate rows"
            value={profile.duplicate_row_count.toLocaleString()}
            detail={profile.duplicate_row_count > 0 ? 'Optional removal available' : 'None detected'}
          />
          <StatCard
            label="Columns with missing data"
            value={missingCols.length}
            detail={`of ${profile.column_count} total`}
          />
        </div>

        {profile.warnings.length === 0 ? (
          <AlertBox tone="success" title="No structural quality warnings detected">
            No missingness hotspots, duplicate rows, constant columns, or likely identifiers were flagged.
          </AlertBox>
        ) : (
          <Panel className="divide-y" >
            {profile.warnings.map((w, idx) => (
              <div
                key={`${w.code}-${w.column ?? idx}`}
                className="flex items-start gap-3 px-4 py-3 text-[13px]"
                style={{ borderColor: 'var(--border)' }}
              >
                {w.severity === 'info' ? (
                  <Info size={16} className="shrink-0 mt-0.5" style={{ color: 'var(--accent)' }} />
                ) : (
                  <AlertTriangle
                    size={16}
                    className="shrink-0 mt-0.5"
                    style={{ color: w.severity === 'error' ? 'var(--error)' : 'var(--warning)' }}
                  />
                )}
                <div className="flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-medium" style={{ color: 'var(--text)' }}>
                      {w.message}
                    </span>
                    <Badge tone={w.severity === 'error' ? 'error' : w.severity === 'warning' ? 'warning' : 'accent'}>
                      {w.code.replace(/_/g, ' ')}
                    </Badge>
                  </div>
                </div>
              </div>
            ))}
          </Panel>
        )}

        {missingChart && (
          <Panel className="p-4">
            <PlotlyChart
              data={missingChart.data}
              layout={missingChart.layout}
              height={260}
              dark={dark}
              ariaLabel="Missing values percentage by column"
            />
          </Panel>
        )}
      </div>
    )
  }

  if (section === 'statistics') {
    const numCols = profile.columns.filter((c) => c.numeric_stats)
    const catCols = profile.columns.filter((c) => !c.numeric_stats && c.top_values.length > 0)
    return (
      <div className="space-y-5">
        <SectionHeader
          title="Descriptive statistics"
          subtitle="Summary quartiles for numeric columns and top value frequencies for categorical columns."
        />
        <Panel className="overflow-hidden">
          <div className="px-4 py-3 border-b text-[14px] font-semibold" style={{ borderColor: 'var(--border)', color: 'var(--text)' }}>
            Numeric features ({numCols.length})
          </div>
          {numCols.length === 0 ? (
            <div className="px-4 py-6 text-[13px]" style={{ color: 'var(--text-muted)' }}>No numeric columns found.</div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-[12.5px] tabular-nums">
                <thead>
                  <tr style={{ backgroundColor: 'var(--surface-subtle)' }}>
                    {['Column', 'Non-null', 'Min', 'P25', 'Median', 'Mean', 'P75', 'Max', 'Std'].map((h, i) => (
                      <th key={h} className={`px-3 py-2.5 border-b font-medium ${i > 0 ? 'text-right' : ''}`} style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {numCols.map((c) => {
                    const s = c.numeric_stats!
                    return (
                      <tr key={c.name} className="dp-row-hover border-b last:border-b-0" style={{ borderColor: 'var(--border)' }}>
                        <td className="px-3 py-2 font-mono-code font-medium" style={{ color: 'var(--text)' }}>{c.name}</td>
                        <td className="px-3 py-2 text-right">{c.non_null_count.toLocaleString()}</td>
                        <td className="px-3 py-2 text-right">{s.min?.toLocaleString() ?? '—'}</td>
                        <td className="px-3 py-2 text-right">{s.p25?.toLocaleString() ?? '—'}</td>
                        <td className="px-3 py-2 text-right font-medium" style={{ color: 'var(--text)' }}>{s.median?.toLocaleString() ?? '—'}</td>
                        <td className="px-3 py-2 text-right">{s.mean?.toLocaleString() ?? '—'}</td>
                        <td className="px-3 py-2 text-right">{s.p75?.toLocaleString() ?? '—'}</td>
                        <td className="px-3 py-2 text-right">{s.max?.toLocaleString() ?? '—'}</td>
                        <td className="px-3 py-2 text-right">{s.std?.toLocaleString() ?? '—'}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </Panel>

        {catCols.length > 0 && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {catCols.map((c) => (
              <Panel key={c.name} className="p-4 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="font-mono-code text-[13.5px] font-semibold" style={{ color: 'var(--text)' }}>{c.name}</span>
                  <Badge>{c.unique_count} unique</Badge>
                </div>
                <div className="space-y-1.5">
                  {c.top_values.slice(0, 5).map((tv) => {
                    const pct = (tv.count / Math.max(c.non_null_count, 1)) * 100
                    return (
                      <div key={tv.value} className="space-y-0.5 text-[12px]">
                        <div className="flex justify-between gap-2">
                          <span className="truncate font-mono-code" style={{ color: 'var(--text-secondary)' }}>{tv.value}</span>
                          <span className="tabular-nums shrink-0" style={{ color: 'var(--text-muted)' }}>
                            {tv.count} ({pct.toFixed(1)}%)
                          </span>
                        </div>
                        <div className="h-1.5 rounded-full overflow-hidden" style={{ backgroundColor: 'var(--surface-subtle)' }}>
                          <div className="h-full rounded-full" style={{ width: `${pct}%`, backgroundColor: 'var(--accent-strong)' }} />
                        </div>
                      </div>
                    )
                  })}
                </div>
              </Panel>
            ))}
          </div>
        )}
      </div>
    )
  }

  if (section === 'correlations') {
    return (
      <div className="space-y-5">
        <SectionHeader
          title="Feature correlations"
          subtitle="Pearson correlation heatmap across numeric columns to spot redundancy and potential target leakage."
        />
        {!correlations ? (
          <Panel className="p-8 text-center text-[13px]"><span style={{ color: 'var(--text-muted)' }}>Computing correlation matrix…</span></Panel>
        ) : correlations.columns.length < 2 ? (
          <AlertBox tone="info">At least two numeric columns are required to compute a correlation matrix.</AlertBox>
        ) : (
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
            <Panel className="xl:col-span-8 p-4">
              <PlotlyChart
                data={[
                  {
                    type: 'heatmap',
                    z: correlations.matrix,
                    x: correlations.columns,
                    y: correlations.columns,
                    zmin: -1,
                    zmax: 1,
                    colorscale: dark
                      ? [
                          [0, '#b45309'],
                          [0.5, '#18181b'],
                          [1, '#3b82f6'],
                        ]
                      : [
                          [0, '#d97706'],
                          [0.5, '#fafafa'],
                          [1, '#2563eb'],
                        ],
                    text: correlations.matrix.map((row) => row.map((v) => (v === null ? '' : v.toFixed(2)))),
                    texttemplate: '%{text}',
                    textfont: { size: 11 },
                    hovertemplate: '%{y} vs %{x}: r = %{z:.3f}<extra></extra>',
                  },
                ]}
                layout={{
                  title: { text: 'Numeric Pearson correlation matrix', font: { size: 13 } },
                  margin: { l: 120, r: 24, t: 36, b: 90 },
                  xaxis: { tickangle: -25, automargin: true },
                  yaxis: { autorange: 'reversed', automargin: true },
                }}
                height={Math.max(320, correlations.columns.length * 46)}
                dark={dark}
                ariaLabel="Pearson correlation heatmap for numeric columns"
              />
            </Panel>
            <Panel className="xl:col-span-4 p-4 space-y-3">
              <div>
                <h3 className="text-[14px] font-semibold" style={{ color: 'var(--text)' }}>
                  Strong pairs (|r| ≥ 0.65)
                </h3>
                <p className="text-[12px]" style={{ color: 'var(--text-muted)' }}>
                  Inspect highly correlated columns before training linear models.
                </p>
              </div>
              {correlations.strong_pairs.length === 0 ? (
                <AlertBox tone="success">No strongly correlated numeric pairs detected.</AlertBox>
              ) : (
                <div className="space-y-2">
                  {correlations.strong_pairs.map((p) => (
                    <div
                      key={`${p.col_a}-${p.col_b}`}
                      className="flex items-center justify-between gap-2 rounded-lg border px-3 py-2 text-[12px]"
                      style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)' }}
                    >
                      <div className="font-mono-code truncate" style={{ color: 'var(--text)' }}>
                        {p.col_a} ↔ {p.col_b}
                      </div>
                      <Badge tone={Math.abs(p.r) >= 0.9 ? 'error' : 'warning'} mono>
                        r={p.r.toFixed(2)}
                      </Badge>
                    </div>
                  ))}
                </div>
              )}
            </Panel>
          </div>
        )}
      </div>
    )
  }

  // Overview section
  return (
    <div className="space-y-5">
      <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-5 gap-3">
        <StatCard
          label="Rows"
          value={profile.row_count.toLocaleString()}
          detail={`${formatBytes(profile.size_bytes)} file`}
        />
        <StatCard
          label="Columns"
          value={profile.column_count}
          detail={`${profile.columns.filter((c) => c.inferred_type === 'numeric').length} numeric`}
        />
        <StatCard
          label="Missing values"
          value={profile.missing_cells.toLocaleString()}
          detail={`${profile.missing_percent}% of cells`}
        />
        <StatCard
          label="Duplicates"
          value={profile.duplicate_row_count.toLocaleString()}
          detail={profile.duplicate_row_count > 0 ? 'Optional removal' : 'None detected'}
        />
        <StatCard
          label="Memory usage"
          value={formatBytes(profile.memory_bytes || profile.size_bytes)}
          detail={`${profile.extension.toUpperCase().slice(1)} in-memory`}
        />
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <Panel className="xl:col-span-7 overflow-hidden">
          <div
            className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b"
            style={{ borderColor: 'var(--border)' }}
          >
            <div>
              <h3 className="text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>
                Column schema
              </h3>
              <p className="text-[12px]" style={{ color: 'var(--text-muted)' }}>
                Select a column to inspect its distribution and summary statistics.
              </p>
            </div>
            <div className="relative">
              <Search
                size={14}
                className="absolute left-2.5 top-1/2 -translate-y-1/2"
                style={{ color: 'var(--text-muted)' }}
              />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filter columns…"
                className="pl-8 pr-3 py-1.5 text-[12.5px] rounded-md border"
                style={{
                  backgroundColor: 'var(--surface-subtle)',
                  borderColor: 'var(--border)',
                  color: 'var(--text)',
                }}
              />
            </div>
          </div>
          <div className="overflow-x-auto max-h-[420px] overflow-y-auto">
            <table className="w-full text-left border-collapse text-[12.5px] tabular-nums">
              <thead className="sticky top-0 z-10" style={{ backgroundColor: 'var(--surface-subtle)' }}>
                <tr>
                  {(
                    [
                      ['name', 'Column', 'px-4 text-left'],
                      ['type', 'Type', 'px-3 text-left'],
                      ['missing', 'Missing', 'px-3 text-right'],
                      ['unique', 'Unique', 'px-3 text-right'],
                    ] as const
                  ).map(([key, label, cls]) => (
                    <th key={key} className={`${cls} py-2 font-medium border-b`} style={{ color: sortKey === key ? 'var(--accent)' : 'var(--text-muted)', borderColor: 'var(--border)' }}>
                      <button
                        onClick={() => toggleSort(key)}
                        className="inline-flex items-center gap-1 cursor-pointer hover:opacity-80"
                      >
                        {label}
                        <ArrowUpDown size={11} />
                      </button>
                    </th>
                  ))}
                  <th className="px-3 py-2 font-medium border-b" style={{ color: 'var(--text-muted)', borderColor: 'var(--border)' }}>Flags</th>
                </tr>
              </thead>
              <tbody>
                {filteredColumns.map((col) => {
                  const active = col.name === selectedCol?.name
                  return (
                    <tr
                      key={col.name}
                      onClick={() => setSelectedColName(col.name)}
                      className="dp-row-hover border-b last:border-b-0 cursor-pointer"
                      style={{
                        borderColor: 'var(--border)',
                        backgroundColor: active ? 'var(--accent-soft)' : 'transparent',
                      }}
                    >
                      <td className="px-4 py-2.5 font-mono-code font-medium" style={{ color: 'var(--text)' }}>
                        {col.name}
                      </td>
                      <td className="px-3 py-2.5">
                        <Badge tone={col.inferred_type === 'numeric' ? 'accent' : 'neutral'}>
                          {col.inferred_type}
                        </Badge>
                      </td>
                      <td
                        className="px-3 py-2.5 text-right"
                        style={{ color: col.missing_count > 0 ? 'var(--warning)' : 'var(--text-secondary)' }}
                      >
                        {col.missing_count > 0 ? `${col.missing_percent}%` : '0%'}
                      </td>
                      <td className="px-3 py-2.5 text-right" style={{ color: 'var(--text-secondary)' }}>
                        {col.unique_count.toLocaleString()}
                      </td>
                      <td className="px-3 py-2.5">
                        {col.warnings.length > 0 ? (
                          <Badge tone="warning">{col.warnings.length} warning{col.warnings.length > 1 ? 's' : ''}</Badge>
                        ) : (
                          <span style={{ color: 'var(--text-muted)' }}>—</span>
                        )}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Panel>

        <Panel className="xl:col-span-5 p-4 flex flex-col gap-3">
          {selectedCol ? (
            <>
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="font-mono-code text-[15px] font-semibold" style={{ color: 'var(--text)' }}>
                    {selectedCol.name}
                  </div>
                  <div className="text-[12px]" style={{ color: 'var(--text-muted)' }}>
                    dtype: <span className="font-mono-code">{selectedCol.dtype}</span> · {selectedCol.non_null_count.toLocaleString()} non-null · {selectedCol.unique_count.toLocaleString()} unique
                  </div>
                </div>
                <Badge tone={selectedCol.inferred_type === 'numeric' ? 'accent' : 'neutral'}>
                  {selectedCol.inferred_type}
                </Badge>
              </div>

              {selectedCol.warnings.length > 0 && (
                <AlertBox tone="warning">
                  <ul className="list-disc pl-4 space-y-0.5 text-[12px]">
                    {selectedCol.warnings.map((w, i) => (
                      <li key={i}>{w}</li>
                    ))}
                  </ul>
                </AlertBox>
              )}

              {distributionChart && (
                <PlotlyChart
                  data={distributionChart.data}
                  layout={distributionChart.layout}
                  height={230}
                  dark={dark}
                  ariaLabel={`Distribution chart for ${selectedCol.name}`}
                />
              )}

              {selectedCol.numeric_stats && (
                <div className="grid grid-cols-3 gap-2 pt-1 tabular-nums">
                  {[
                    ['Min', selectedCol.numeric_stats.min],
                    ['Median', selectedCol.numeric_stats.median],
                    ['Max', selectedCol.numeric_stats.max],
                    ['Mean', selectedCol.numeric_stats.mean],
                    ['Std dev', selectedCol.numeric_stats.std],
                    ['IQR', selectedCol.numeric_stats.p75 !== null && selectedCol.numeric_stats.p25 !== null ? +(selectedCol.numeric_stats.p75 - selectedCol.numeric_stats.p25).toFixed(3) : null],
                  ].map(([lbl, v]) => (
                    <div
                      key={lbl as string}
                      className="rounded border px-2.5 py-2"
                      style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)' }}
                    >
                      <div className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
                        {lbl}
                      </div>
                      <div className="text-[13px] font-medium" style={{ color: 'var(--text)' }}>
                        {v === null || v === undefined ? '—' : Number(v).toLocaleString()}
                      </div>
                    </div>
                  ))}
                </div>
              )}

              <div className="pt-2 border-t flex flex-wrap gap-2 mt-auto" style={{ borderColor: 'var(--border)' }}>
                <Button size="sm" variant="secondary" onClick={onGoToPreparation}>
                  Configure preparation
                </Button>
                <Button size="sm" variant="primary" onClick={onGoToExperiment}>
                  Set up experiment
                </Button>
              </div>
            </>
          ) : (
            <div className="text-[13px]" style={{ color: 'var(--text-muted)' }}>
              Select a column to inspect details.
            </div>
          )}
        </Panel>
      </div>

      <Panel className="px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-[12px]">
        <div style={{ color: 'var(--text-secondary)' }}>
          Content fingerprint (SHA-256):{' '}
          <span className="font-mono-code" style={{ color: 'var(--text)' }}>
            {profile.content_fingerprint.slice(0, 24)}…
          </span>
        </div>
        <div style={{ color: 'var(--text-muted)' }}>
          {lineage && lineage.parents.length > 0
            ? `Derived via ${lineage.lineage_operation} from: ${lineage.parents.map((p) => p.filename).join(', ')}`
            : 'Raw upload stored immutably outside public folders.'}
        </div>
      </Panel>
    </div>
  )
}
