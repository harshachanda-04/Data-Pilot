import React, { useEffect, useState } from 'react'
import { CheckCircle2, Eye, Sparkles, Trash2, Undo2 } from 'lucide-react'
import { AlertBox, Badge, Button, Panel, StatCard } from '../../components/ui'
import { api, formatRelativeDate } from '../../lib/api'
import type {
  CleaningAnalysisResponse,
  CleaningOperation,
  CleaningPreviewResponse,
  DatasetProfile,
} from '../../types/api'

interface CleaningAssistantViewProps {
  profile: DatasetProfile
  onProfileUpdated: (next: DatasetProfile) => void
}

function opKey(op: CleaningOperation): string {
  return `${op.kind}:${op.column ?? '__all__'}`
}

export const CleaningAssistantView: React.FC<CleaningAssistantViewProps> = ({
  profile,
  onProfileUpdated,
}) => {
  const [analysis, setAnalysis] = useState<CleaningAnalysisResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [ops, setOps] = useState<CleaningOperation[]>([])
  const [preview, setPreview] = useState<CleaningPreviewResponse | null>(null)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<{ tone: 'success' | 'info' | 'error'; text: string } | null>(null)

  async function refresh() {
    setLoading(true)
    setError(null)
    try {
      setAnalysis(await api.analyzeCleaning(profile.dataset_id))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not analyze cleaning issues.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    setOps([])
    setPreview(null)
    setMsg(null)
    void refresh()
  }, [profile.dataset_id])

  function upsertOp(next: CleaningOperation) {
    setPreview(null)
    setOps((prev) => {
      const k = opKey(next)
      const exists = prev.some((o) => opKey(o) === k)
      return exists ? prev.map((o) => (opKey(o) === k ? next : o)) : [...prev, next]
    })
  }

  function removeOp(key: string) {
    setPreview(null)
    setOps((prev) => prev.filter((o) => opKey(o) !== key))
  }

  function hasOp(kind: CleaningOperation['kind'], col?: string): boolean {
    return ops.some((o) => o.kind === kind && (o.column ?? '__all__') === (col ?? '__all__'))
  }

  function selectAllRecommended() {
    if (!analysis) return
    const next: CleaningOperation[] = []
    if (analysis.duplicates.count > 0) next.push({ kind: 'drop_duplicates' })
    for (const wt of analysis.wrong_types) {
      next.push({ kind: 'convert_type', column: wt.column, target_type: wt.suggested_type })
    }
    for (const mr of analysis.missing_recommendations) {
      next.push({
        kind: 'fill_missing',
        column: mr.column,
        strategy: mr.recommended_strategy,
        fill_value: mr.recommended_strategy === 'constant' ? 'missing' : undefined,
      })
    }
    for (const ic of analysis.inconsistent_categories) {
      next.push({ kind: 'normalize_categories', column: ic.column, mapping: ic.mapping })
    }
    setOps(next)
    setPreview(null)
  }

  async function handlePreview() {
    if (!ops.length) return
    setBusy(true)
    setMsg(null)
    try {
      setPreview(await api.previewCleaning(profile.dataset_id, ops))
    } catch (err) {
      setMsg({ tone: 'error', text: err instanceof Error ? err.message : 'Preview failed.' })
    } finally {
      setBusy(false)
    }
  }

  async function handleApply() {
    if (!ops.length) return
    setBusy(true)
    setMsg(null)
    try {
      const res = await api.applyCleaning(profile.dataset_id, ops)
      onProfileUpdated(res.profile)
      setOps([])
      setPreview(null)
      setMsg({ tone: 'success', text: `Applied: ${res.changes.join(' · ')}` })
      void refresh()
    } catch (err) {
      setMsg({ tone: 'error', text: err instanceof Error ? err.message : 'Apply failed.' })
    } finally {
      setBusy(false)
    }
  }

  async function handleUndo() {
    setBusy(true)
    setMsg(null)
    try {
      const res = await api.undoCleaning(profile.dataset_id)
      onProfileUpdated(res.profile)
      setPreview(null)
      setMsg({ tone: 'info', text: `Reverted: ${res.reverted_step}` })
      void refresh()
    } catch (err) {
      setMsg({ tone: 'error', text: err instanceof Error ? err.message : 'Undo failed.' })
    } finally {
      setBusy(false)
    }
  }

  if (loading) {
    return (
      <Panel className="p-8 text-center text-[13px]">
        <span style={{ color: 'var(--text-muted)' }}>Scanning dataset for duplicates, wrong types, missing values, and inconsistent categories…</span>
      </Panel>
    )
  }

  if (error || !analysis) {
    return <AlertBox tone="error" title="Cleaning scan failed">{error || 'No analysis available.'}</AlertBox>
  }

  const totalIssues =
    (analysis.duplicates.count > 0 ? 1 : 0) +
    analysis.wrong_types.length +
    analysis.missing_recommendations.length +
    analysis.inconsistent_categories.length

  return (
    <div className="space-y-5">
      {/* Summary & controls */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <StatCard label="Duplicate rows" value={analysis.duplicates.count.toLocaleString()} />
        <StatCard label="Wrong data types" value={String(analysis.wrong_types.length)} />
        <StatCard label="Columns w/ missing" value={String(analysis.missing_recommendations.length)} />
        <StatCard label="Inconsistent categories" value={String(analysis.inconsistent_categories.length)} />
      </div>

      <Panel className="p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2 text-[13px]">
          <Sparkles size={15} style={{ color: 'var(--accent)' }} />
          <span style={{ color: 'var(--text)' }}>
            {totalIssues === 0
              ? 'Dataset looks clean — no obvious issues detected.'
              : `${totalIssues} issue group(s) detected · ${ops.length} queued operation(s)`}
          </span>
          {analysis.undo_steps_available > 0 && (
            <Badge tone="neutral">{analysis.undo_steps_available} undo step(s)</Badge>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {totalIssues > 0 && (
            <Button size="sm" variant="secondary" onClick={selectAllRecommended}>
              Select all recommended
            </Button>
          )}
          <Button size="sm" variant="secondary" disabled={busy || ops.length === 0} onClick={() => void handlePreview()}>
            <Eye size={14} /> Preview before / after
          </Button>
          <Button size="sm" variant="primary" disabled={busy || ops.length === 0} onClick={() => void handleApply()}>
            <CheckCircle2 size={14} /> Apply cleaning ({ops.length})
          </Button>
          <Button size="sm" variant="secondary" disabled={busy || analysis.undo_steps_available === 0} onClick={() => void handleUndo()}>
            <Undo2 size={14} /> Undo
          </Button>
        </div>
      </Panel>

      {msg && <AlertBox tone={msg.tone}>{msg.text}</AlertBox>}

      {/* Detected issue cards */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* 1. Duplicate records */}
        <Panel className="p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-[14px] font-semibold" style={{ color: 'var(--text)' }}>1. Duplicate records</h3>
            <Badge tone={analysis.duplicates.count > 0 ? 'warning' : 'success'}>
              {analysis.duplicates.count} duplicate(s)
            </Badge>
          </div>
          {analysis.duplicates.count === 0 ? (
            <p className="text-[12.5px]" style={{ color: 'var(--text-muted)' }}>No exact duplicate rows found.</p>
          ) : (
            <div className="flex items-center justify-between gap-2 text-[12.5px]">
              <span style={{ color: 'var(--text-secondary)' }}>Remove exact duplicate rows while keeping the first occurrence.</span>
              <Button
                size="sm"
                variant={hasOp('drop_duplicates') ? 'primary' : 'secondary'}
                onClick={() =>
                  hasOp('drop_duplicates') ? removeOp(opKey({ kind: 'drop_duplicates' })) : upsertOp({ kind: 'drop_duplicates' })
                }
              >
                {hasOp('drop_duplicates') ? 'Queued' : 'Queue fix'}
              </Button>
            </div>
          )}
        </Panel>

        {/* 2. Incorrect data types */}
        <Panel className="p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-[14px] font-semibold" style={{ color: 'var(--text)' }}>2. Incorrect data types</h3>
            <Badge tone={analysis.wrong_types.length > 0 ? 'warning' : 'success'}>
              {analysis.wrong_types.length} issue(s)
            </Badge>
          </div>
          {analysis.wrong_types.length === 0 ? (
            <p className="text-[12.5px]" style={{ color: 'var(--text-muted)' }}>All column dtypes match their values.</p>
          ) : (
            <div className="space-y-2">
              {analysis.wrong_types.map((wt) => {
                const queued = hasOp('convert_type', wt.column)
                return (
                  <div key={wt.column} className="rounded-md border p-2.5 flex items-center justify-between gap-2 text-[12px]" style={{ borderColor: 'var(--border)', backgroundColor: 'var(--surface-subtle)' }}>
                    <div className="min-w-0">
                      <div className="font-mono-code font-semibold" style={{ color: 'var(--text)' }}>
                        {wt.column} <Badge>{wt.current_type} → {wt.suggested_type}</Badge>
                      </div>
                      <div className="mt-0.5" style={{ color: 'var(--text-muted)' }}>{wt.reason}</div>
                    </div>
                    <Button
                      size="sm"
                      variant={queued ? 'primary' : 'secondary'}
                      onClick={() =>
                        queued
                          ? removeOp(opKey({ kind: 'convert_type', column: wt.column }))
                          : upsertOp({ kind: 'convert_type', column: wt.column, target_type: wt.suggested_type })
                      }
                    >
                      {queued ? 'Queued' : 'Convert'}
                    </Button>
                  </div>
                )
              })}
            </div>
          )}
        </Panel>

        {/* 3. Missing-value strategy recommendations */}
        <Panel className="p-4 space-y-3 lg:col-span-2">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-[14px] font-semibold" style={{ color: 'var(--text)' }}>3. Missing-value recommendations (SciPy skew/outlier aware)</h3>
            <Badge tone={analysis.missing_recommendations.length > 0 ? 'warning' : 'success'}>
              {analysis.missing_recommendations.length} column(s)
            </Badge>
          </div>
          {analysis.missing_recommendations.length === 0 ? (
            <p className="text-[12.5px]" style={{ color: 'var(--text-muted)' }}>No missing values detected.</p>
          ) : (
            <div className="space-y-2">
              {analysis.missing_recommendations.map((mr) => {
                const existing = ops.find((o) => o.kind === 'fill_missing' && o.column === mr.column)
                return (
                  <div key={mr.column} className="rounded-md border p-3 flex flex-wrap items-center justify-between gap-3 text-[12px]" style={{ borderColor: 'var(--border)', backgroundColor: 'var(--surface-subtle)' }}>
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-1.5 font-mono-code font-semibold" style={{ color: 'var(--text)' }}>
                        {mr.column}
                        <Badge tone="warning">{mr.missing_count} missing ({mr.missing_pct}%)</Badge>
                        <Badge tone="accent">recommended: {mr.recommended_strategy}</Badge>
                      </div>
                      <div className="mt-0.5" style={{ color: 'var(--text-secondary)' }}>{mr.reason}</div>
                    </div>
                    <div className="flex items-center gap-2">
                      <select
                        value={existing?.strategy ?? mr.recommended_strategy}
                        onChange={(e) =>
                          upsertOp({
                            kind: 'fill_missing',
                            column: mr.column,
                            strategy: e.target.value as CleaningOperation['strategy'],
                            fill_value: e.target.value === 'constant' ? 'missing' : undefined,
                          })
                        }
                        className="rounded border px-2 py-1 text-[12px]"
                        style={{ backgroundColor: 'var(--surface)', borderColor: 'var(--border)', color: 'var(--text)' }}
                        aria-label={`Missing strategy for ${mr.column}`}
                      >
                        {mr.inferred_type === 'numeric' && (
                          <>
                            <option value="median">median</option>
                            <option value="mean">mean</option>
                          </>
                        )}
                        <option value="mode">mode</option>
                        <option value="constant">constant ('missing')</option>
                        <option value="drop_rows">drop rows</option>
                        <option value="drop_column">drop column</option>
                      </select>
                      <Button
                        size="sm"
                        variant={existing ? 'primary' : 'secondary'}
                        onClick={() =>
                          existing
                            ? removeOp(opKey({ kind: 'fill_missing', column: mr.column }))
                            : upsertOp({
                                kind: 'fill_missing',
                                column: mr.column,
                                strategy: mr.recommended_strategy,
                                fill_value: mr.recommended_strategy === 'constant' ? 'missing' : undefined,
                              })
                        }
                      >
                        {existing ? 'Queued' : 'Queue'}
                      </Button>
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </Panel>

        {/* 4. Inconsistent categorical values */}
        <Panel className="p-4 space-y-3 lg:col-span-2">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-[14px] font-semibold" style={{ color: 'var(--text)' }}>4. Inconsistent categorical values</h3>
            <Badge tone={analysis.inconsistent_categories.length > 0 ? 'warning' : 'success'}>
              {analysis.inconsistent_categories.length} column(s)
            </Badge>
          </div>
          {analysis.inconsistent_categories.length === 0 ? (
            <p className="text-[12.5px]" style={{ color: 'var(--text-muted)' }}>No casing, spacing, or near-duplicate label mismatches found.</p>
          ) : (
            <div className="space-y-2">
              {analysis.inconsistent_categories.map((ic) => {
                const queued = hasOp('normalize_categories', ic.column)
                return (
                  <div key={ic.column} className="rounded-md border p-3 flex flex-wrap items-center justify-between gap-3 text-[12px]" style={{ borderColor: 'var(--border)', backgroundColor: 'var(--surface-subtle)' }}>
                    <div className="min-w-0 flex-1">
                      <div className="font-mono-code font-semibold flex flex-wrap items-center gap-1.5" style={{ color: 'var(--text)' }}>
                        {ic.column}
                        <Badge tone="warning">{ic.affected_rows} rows affected</Badge>
                      </div>
                      <div className="mt-1 font-mono-code text-[11.5px]" style={{ color: 'var(--text-secondary)' }}>
                        {ic.examples.join(' · ')}
                      </div>
                    </div>
                    <Button
                      size="sm"
                      variant={queued ? 'primary' : 'secondary'}
                      onClick={() =>
                        queued
                          ? removeOp(opKey({ kind: 'normalize_categories', column: ic.column }))
                          : upsertOp({ kind: 'normalize_categories', column: ic.column, mapping: ic.mapping })
                      }
                    >
                      {queued ? 'Queued' : 'Standardize'}
                    </Button>
                  </div>
                )
              })}
            </div>
          )}
        </Panel>
      </div>

      {/* Queued operations list */}
      {ops.length > 0 && (
        <Panel className="p-4 space-y-2">
          <div className="text-[13px] font-semibold" style={{ color: 'var(--text)' }}>Queued operations ({ops.length})</div>
          <div className="flex flex-wrap gap-1.5">
            {ops.map((o) => {
              const k = opKey(o)
              return (
                <span key={k} className="inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[12px] font-mono-code" style={{ borderColor: 'var(--accent-border)', backgroundColor: 'var(--accent-soft)', color: 'var(--text)' }}>
                  {o.kind}{o.column ? `(${o.column})` : ''}{o.strategy ? `=${o.strategy}` : o.target_type ? `→${o.target_type}` : ''}
                  <button type="button" onClick={() => removeOp(k)} className="cursor-pointer opacity-70 hover:opacity-100" aria-label={`Remove ${k}`}>
                    <Trash2 size={12} />
                  </button>
                </span>
              )
            })}
          </div>
        </Panel>
      )}

      {/* Before vs After Preview */}
      {preview && (
        <Panel className="p-4 space-y-4">
          <h3 className="text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>Before vs after preview (not yet saved)</h3>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <StatCard label="Rows" value={`${preview.rows_before} → ${preview.rows_after}`} />
            <StatCard label="Columns" value={`${preview.columns_before} → ${preview.columns_after}`} />
            <StatCard label="Missing cells" value={`${preview.missing_before} → ${preview.missing_after}`} />
            <StatCard label="Duplicates" value={`${preview.duplicates_before} → ${preview.duplicates_after}`} />
          </div>
          {preview.changes.length > 0 && (
            <ul className="list-disc pl-5 text-[12.5px] space-y-0.5" style={{ color: 'var(--text-secondary)' }}>
              {preview.changes.map((c, i) => <li key={i}>{c}</li>)}
            </ul>
          )}
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
            {[
              { title: 'Before (first 10 rows)', cols: preview.before_columns, rows: preview.before_rows },
              { title: 'After (first 10 rows)', cols: preview.after_columns, rows: preview.after_rows },
            ].map((tbl) => (
              <div key={tbl.title} className="space-y-1.5 min-w-0">
                <div className="text-[12px] font-semibold" style={{ color: 'var(--text-muted)' }}>{tbl.title}</div>
                <div className="overflow-x-auto border rounded-md" style={{ borderColor: 'var(--border)' }}>
                  <table className="w-full text-left border-collapse text-[11.5px] font-mono-code">
                    <thead>
                      <tr style={{ backgroundColor: 'var(--surface-subtle)' }}>
                        {tbl.cols.slice(0, 8).map((c) => (
                          <th key={c} className="px-2 py-1.5 border-b whitespace-nowrap" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>{c}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {tbl.rows.map((r, ri) => (
                        <tr key={ri} className="border-b last:border-b-0" style={{ borderColor: 'var(--border)' }}>
                          {tbl.cols.slice(0, 8).map((c) => (
                            <td key={c} className="px-2 py-1 whitespace-nowrap max-w-[140px] truncate" style={{ color: 'var(--text-secondary)' }}>
                              {r[c] === null || r[c] === undefined ? 'null' : String(r[c])}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ))}
          </div>
        </Panel>
      )}

      {/* Undo history */}
      {analysis.history.length > 0 && (
        <Panel className="overflow-hidden">
          <div className="px-4 py-2.5 border-b text-[13px] font-semibold" style={{ borderColor: 'var(--border)', color: 'var(--text)' }}>
            Cleaning history (most recent first)
          </div>
          <div className="divide-y text-[12px]" style={{ borderColor: 'var(--border)' }}>
            {analysis.history.map((h) => (
              <div key={h.step_id} className="px-4 py-2 flex items-center justify-between gap-2">
                <span style={{ color: 'var(--text)' }}>{h.summary}</span>
                <span className="tabular-nums" style={{ color: 'var(--text-muted)' }}>{formatRelativeDate(h.applied_at)}</span>
              </div>
            ))}
          </div>
        </Panel>
      )}
    </div>
  )
}
