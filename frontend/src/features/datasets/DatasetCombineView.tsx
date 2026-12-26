import React, { useEffect, useState } from 'react'
import { GitMerge, Layers } from 'lucide-react'
import { AlertBox, Badge, Button, EmptyState, Panel, SectionHeader, StatCard } from '../../components/ui'
import { api, ApiError } from '../../lib/api'
import type {
  CombinePreviewResponse,
  CompatibilityResponse,
  DatasetListItem,
  DatasetProfile,
} from '../../types/api'

interface DatasetCombineViewProps {
  datasets: DatasetListItem[]
  onCombined: (profile: DatasetProfile) => void
  onUploadMore: () => void
}

export const DatasetCombineView: React.FC<DatasetCombineViewProps> = ({
  datasets,
  onCombined,
  onUploadMore,
}) => {
  const [selectedIds, setSelectedIds] = useState<string[]>(() =>
    datasets.slice(0, 2).map((d) => d.dataset_id),
  )
  const [compat, setCompat] = useState<CompatibilityResponse | null>(null)
  const [mode, setMode] = useState<'concat' | 'merge'>('concat')
  const [align, setAlign] = useState<'union' | 'intersection'>('union')
  const [addSource, setAddSource] = useState(true)
  const [joinKey, setJoinKey] = useState('')
  const [joinType, setJoinType] = useState<'inner' | 'left' | 'right' | 'full'>('left')
  const [outputName, setOutputName] = useState('combined_dataset.csv')
  const [preview, setPreview] = useState<CombinePreviewResponse | null>(null)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<{ message: string; hint?: string } | null>(null)

  useEffect(() => {
    if (selectedIds.length < 2) {
      setCompat(null)
      setPreview(null)
      return
    }
    let active = true
    setError(null)
    api
      .checkCompatibility(selectedIds)
      .then((res) => {
        if (!active) return
        setCompat(res)
        setMode(res.recommended_mode)
        if (res.candidate_keys.length > 0) setJoinKey(res.candidate_keys[0].column)
        else if (res.common_columns.length > 0) setJoinKey(res.common_columns[0])
        else setJoinKey('')
      })
      .catch((err) => {
        if (active) setError({ message: err instanceof ApiError ? err.message : 'Compatibility check failed.' })
      })
    return () => {
      active = false
    }
  }, [selectedIds.join(',')])

  async function handlePreview() {
    if (selectedIds.length < 2) return
    setError(null)
    setPreview(null)
    try {
      const res = await api.previewCombine({
        dataset_ids: selectedIds,
        output_name: outputName,
        mode,
        align,
        add_source_column: addSource,
        join_key: mode === 'merge' ? joinKey : null,
        join_type: joinType,
      })
      setPreview(res)
    } catch (err) {
      setError({
        message: err instanceof ApiError ? err.message : 'Preview failed.',
        hint: err instanceof ApiError ? err.hint : undefined,
      })
    }
  }

  async function handleCreate() {
    if (selectedIds.length < 2) return
    setSaving(true)
    setError(null)
    try {
      const created = await api.combineDatasets({
        dataset_ids: selectedIds,
        output_name: outputName,
        mode,
        align,
        add_source_column: addSource,
        join_key: mode === 'merge' ? joinKey : null,
        join_type: joinType,
      })
      onCombined(created)
    } catch (err) {
      setError({
        message: err instanceof ApiError ? err.message : 'Combine failed.',
        hint: err instanceof ApiError ? err.hint : undefined,
      })
    } finally {
      setSaving(false)
    }
  }

  function toggleDataset(id: string) {
    setSelectedIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]))
    setPreview(null)
  }

  if (datasets.length < 2) {
    return (
      <EmptyState
        icon={<GitMerge size={18} />}
        title="Upload at least 2 datasets to combine"
        description="Upload multiple CSV or XLSX files to compare schemas, detect shared join keys, preview unmatched rows, and append or join them without altering originals."
        action={
          <Button variant="primary" onClick={onUploadMore}>
            Upload datasets
          </Button>
        }
      />
    )
  }

  return (
    <div className="space-y-4">
      <SectionHeader
        title="Combine datasets"
        subtitle="Workflow A — Compare schemas, preview joins or appends with unmatched-key diagnostics, and save a new derived dataset while keeping originals immutable."
      />

      <Panel className="p-4 space-y-2.5">
        <div className="text-[12.5px] font-semibold" style={{ color: 'var(--text)' }}>
          1. Select datasets ({selectedIds.length} selected)
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2">
          {datasets.map((d) => {
            const checked = selectedIds.includes(d.dataset_id)
            return (
              <label
                key={d.dataset_id}
                className="flex items-start gap-2.5 rounded-md border p-2.5 cursor-pointer text-[12.5px]"
                style={{
                  borderColor: checked ? 'var(--accent-border)' : 'var(--border)',
                  backgroundColor: checked ? 'var(--accent-soft)' : 'var(--surface-subtle)',
                }}
              >
                <input
                  type="checkbox"
                  checked={checked}
                  onChange={() => toggleDataset(d.dataset_id)}
                  className="mt-0.5"
                />
                <div className="min-w-0">
                  <div className="font-mono-code font-medium truncate" style={{ color: 'var(--text)' }}>
                    {d.filename}
                  </div>
                  <div className="text-[11.5px] tabular-nums" style={{ color: 'var(--text-muted)' }}>
                    {d.row_count.toLocaleString()} rows × {d.column_count} cols
                  </div>
                </div>
              </label>
            )
          })}
        </div>
      </Panel>

      {compat && (
        <div className="space-y-3">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <StatCard label="Datasets" value={compat.dataset_count} />
            <StatCard label="Shared columns" value={`${compat.common_columns.length} / ${compat.all_columns.length}`} />
            <StatCard label="Schema overlap" value={`${compat.schema_overlap_pct}%`} />
            <StatCard label="Suggested mode" value={compat.recommended_mode === 'concat' ? 'Append' : 'Join'} />
          </div>

          <AlertBox tone="info">{compat.summary}</AlertBox>

          {compat.candidate_keys.length > 0 && (
            <Panel className="p-4 space-y-2">
              <div className="text-[12.5px] font-semibold" style={{ color: 'var(--text)' }}>
                Detected candidate join keys (never auto-applied)
              </div>
              <div className="flex flex-wrap gap-2">
                {compat.candidate_keys.map((k) => (
                  <button
                    key={k.column}
                    onClick={() => {
                      setMode('merge')
                      setJoinKey(k.column)
                      setPreview(null)
                    }}
                    className="dp-btn rounded-md border px-2.5 py-1.5 text-[12px] font-mono-code cursor-pointer"
                    style={{
                      backgroundColor: mode === 'merge' && joinKey === k.column ? 'var(--accent-soft)' : 'var(--surface-subtle)',
                      borderColor: mode === 'merge' && joinKey === k.column ? 'var(--accent-border)' : 'var(--border)',
                      color: 'var(--text)',
                    }}
                  >
                    {k.column} · {k.overlap_pct}% match · uniq {k.unique_ratio}
                  </button>
                ))}
              </div>
            </Panel>
          )}
        </div>
      )}

      {selectedIds.length >= 2 && (
        <Panel className="p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-[12.5px] font-semibold" style={{ color: 'var(--text)' }}>
              2. Configure combine operation
            </div>
            <div className="inline-flex rounded-md border p-0.5 text-[12px]" style={{ borderColor: 'var(--border)', backgroundColor: 'var(--surface-subtle)' }}>
              <button
                onClick={() => {
                  setMode('concat')
                  setPreview(null)
                }}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded font-medium cursor-pointer"
                style={{
                  backgroundColor: mode === 'concat' ? 'var(--surface)' : 'transparent',
                  color: mode === 'concat' ? 'var(--text)' : 'var(--text-muted)',
                }}
              >
                <Layers size={13} /> Append rows
              </button>
              <button
                onClick={() => {
                  setMode('merge')
                  setPreview(null)
                }}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded font-medium cursor-pointer"
                style={{
                  backgroundColor: mode === 'merge' ? 'var(--surface)' : 'transparent',
                  color: mode === 'merge' ? 'var(--text)' : 'var(--text-muted)',
                }}
              >
                <GitMerge size={13} /> Join by key
              </button>
            </div>
          </div>

          {mode === 'concat' ? (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-[12.5px]">
              <label>
                <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>Column alignment</span>
                <select
                  value={align}
                  onChange={(e) => {
                    setAlign(e.target.value as 'union' | 'intersection')
                    setPreview(null)
                  }}
                  className="w-full rounded-md border px-2.5 py-1.5"
                  style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
                >
                  <option value="union">Union (keep all columns)</option>
                  <option value="intersection">Intersection (shared columns only)</option>
                </select>
              </label>
              <label className="flex items-center gap-2 pt-5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={addSource}
                  onChange={(e) => {
                    setAddSource(e.target.checked)
                    setPreview(null)
                  }}
                />
                <span style={{ color: 'var(--text)' }}>Add <code className="font-mono-code">_source_file</code> lineage column</span>
              </label>
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-[12.5px]">
              <label>
                <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>Shared join key</span>
                <select
                  value={joinKey}
                  onChange={(e) => {
                    setJoinKey(e.target.value)
                    setPreview(null)
                  }}
                  className="w-full rounded-md border px-2.5 py-1.5 font-mono-code"
                  style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
                >
                  <option value="">— Select key column —</option>
                  {(compat?.common_columns ?? []).map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </label>
              <label>
                <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>Join type</span>
                <select
                  value={joinType}
                  onChange={(e) => {
                    setJoinType(e.target.value as 'inner' | 'left' | 'right' | 'full')
                    setPreview(null)
                  }}
                  className="w-full rounded-md border px-2.5 py-1.5"
                  style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
                >
                  <option value="inner">Inner join (matching keys only)</option>
                  <option value="left">Left join (keep all base rows)</option>
                  <option value="right">Right join (keep all right rows)</option>
                  <option value="full">Full outer join (keep all rows)</option>
                </select>
              </label>
            </div>
          )}

          <div className="flex flex-wrap items-end gap-3 pt-1">
            <label className="text-[12.5px] flex-1 min-w-[200px]">
              <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>Output dataset name</span>
              <input
                type="text"
                value={outputName}
                onChange={(e) => setOutputName(e.target.value)}
                className="w-full rounded-md border px-2.5 py-1.5 font-mono-code"
                style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
              />
            </label>
            <Button variant="secondary" onClick={() => void handlePreview()}>
              Preview result
            </Button>
            <Button variant="primary" disabled={saving || (mode === 'merge' && !joinKey)} onClick={() => void handleCreate()}>
              {saving ? 'Creating…' : 'Create combined dataset'}
            </Button>
          </div>
        </Panel>
      )}

      {error && (
        <AlertBox tone="error" title={error.message}>
          {error.hint || 'Adjust your join/append settings and try again.'}
        </AlertBox>
      )}

      {preview && (
        <Panel className="overflow-hidden">
          <div className="px-4 py-3 border-b flex flex-wrap items-center justify-between gap-2" style={{ borderColor: 'var(--border)' }}>
            <div className="text-[13px] font-semibold" style={{ color: 'var(--text)' }}>
              Pre-confirmation preview ({preview.relationship_stats.output_rows.toLocaleString()} rows × {preview.relationship_stats.output_columns} cols)
            </div>
            <div className="flex flex-wrap gap-1.5 tabular-nums">
              {mode === 'merge' && (
                <>
                  <Badge tone={preview.relationship_stats.unmatched_left > 0 ? 'warning' : 'success'}>
                    unmatched left: {preview.relationship_stats.unmatched_left}
                  </Badge>
                  <Badge tone={preview.relationship_stats.unmatched_right > 0 ? 'warning' : 'success'}>
                    unmatched right: {preview.relationship_stats.unmatched_right}
                  </Badge>
                  <Badge tone={preview.relationship_stats.duplicate_left_keys + preview.relationship_stats.duplicate_right_keys > 0 ? 'warning' : 'neutral'}>
                    dup keys: {preview.relationship_stats.duplicate_left_keys}/{preview.relationship_stats.duplicate_right_keys}
                  </Badge>
                  <Badge tone={preview.relationship_stats.row_multiplication_ratio > 1.2 ? 'warning' : 'neutral'} mono>
                    ×{preview.relationship_stats.row_multiplication_ratio}
                  </Badge>
                </>
              )}
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-[12px] tabular-nums">
              <thead>
                <tr style={{ backgroundColor: 'var(--surface-subtle)' }}>
                  {preview.columns.map((c) => (
                    <th key={c} className="px-3 py-2 border-b font-mono-code font-medium whitespace-nowrap" style={{ borderColor: 'var(--border)', color: 'var(--text)' }}>
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {preview.rows.map((r, i) => (
                  <tr key={i} className="border-b last:border-b-0" style={{ borderColor: 'var(--border)' }}>
                    {preview.columns.map((c) => {
                      const v = r[c]
                      return (
                        <td key={c} className="px-3 py-1.5 whitespace-nowrap" style={{ color: v === null ? 'var(--warning)' : 'var(--text-secondary)' }}>
                          {v === null ? 'null' : String(v)}
                        </td>
                      )
                    })}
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
