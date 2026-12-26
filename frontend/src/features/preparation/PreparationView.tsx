import React, { useEffect, useState } from 'react'
import { RotateCcw, ArrowRight } from 'lucide-react'
import { AlertBox, Badge, Button, Panel, SectionHeader } from '../../components/ui'
import { api, DEFAULT_PREPROCESSING } from '../../lib/api'
import type {
  DatasetProfile,
  PreparationPreviewResponse,
  PreprocessingOptions,
} from '../../types/api'

interface PreparationViewProps {
  profile: DatasetProfile
  targetColumn: string
  excludedFeatures: string[]
  options: PreprocessingOptions
  onChangeExcluded: (cols: string[]) => void
  onChangeOptions: (opts: PreprocessingOptions) => void
  onContinueToExperiment: () => void
}

export const PreparationView: React.FC<PreparationViewProps> = ({
  profile,
  targetColumn,
  excludedFeatures,
  options,
  onChangeExcluded,
  onChangeOptions,
  onContinueToExperiment,
}) => {
  const [preview, setPreview] = useState<PreparationPreviewResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [viewMode, setViewMode] = useState<'after' | 'before'>('after')

  useEffect(() => {
    let active = true
    setLoading(true)
    const timer = setTimeout(() => {
      api
        .preparationPreview(profile.dataset_id, {
          target_column: targetColumn || null,
          included_features: null,
          excluded_features: excludedFeatures,
          preprocessing_options: options,
        })
        .then((res) => {
          if (active) setPreview(res)
        })
        .finally(() => {
          if (active) setLoading(false)
        })
    }, 150)
    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [profile.dataset_id, targetColumn, excludedFeatures, options])

  function toggleExcluded(col: string) {
    if (col === targetColumn) return
    if (excludedFeatures.includes(col)) {
      onChangeExcluded(excludedFeatures.filter((c) => c !== col))
    } else {
      onChangeExcluded([...excludedFeatures, col])
    }
  }

  function handleReset() {
    onChangeExcluded([])
    onChangeOptions({ ...DEFAULT_PREPROCESSING })
  }

  const rowsToShow = viewMode === 'after' ? preview?.preview_rows_after ?? [] : preview?.preview_rows_before ?? []
  const previewCols = rowsToShow.length > 0 ? Object.keys(rowsToShow[0]) : []

  return (
    <div className="space-y-4">
      <SectionHeader
        title="Preparation workbench"
        subtitle="Preview proposed transformations before training. Nothing modifies your raw uploaded file."
        action={
          <div className="flex items-center gap-2">
            <Button size="sm" variant="secondary" onClick={handleReset}>
              <RotateCcw size={14} /> Reset
            </Button>
            <Button size="sm" variant="primary" onClick={onContinueToExperiment}>
              Configure experiment <ArrowRight size={14} />
            </Button>
          </div>
        }
      />

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
        {/* Left: controls */}
        <Panel className="xl:col-span-3 p-4 space-y-4">
          <div className="text-[13px] font-semibold" style={{ color: 'var(--text)' }}>
            Pipeline rules (proposed)
          </div>

          <div className="space-y-3 text-[12.5px]">
            <label className="block">
              <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>
                Numeric imputation
              </span>
              <select
                value={options.numeric_impute}
                onChange={(e) =>
                  onChangeOptions({
                    ...options,
                    numeric_impute: e.target.value as PreprocessingOptions['numeric_impute'],
                  })
                }
                className="w-full rounded-md border px-2.5 py-1.5"
                style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
              >
                <option value="median">Median (robust to outliers)</option>
                <option value="mean">Mean</option>
                <option value="most_frequent">Most frequent</option>
              </select>
            </label>

            <label className="block">
              <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>
                Numeric scaling
              </span>
              <select
                value={options.numeric_scaling}
                onChange={(e) =>
                  onChangeOptions({
                    ...options,
                    numeric_scaling: e.target.value as PreprocessingOptions['numeric_scaling'],
                  })
                }
                className="w-full rounded-md border px-2.5 py-1.5"
                style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
              >
                <option value="standard">StandardScaler (zero mean, unit var)</option>
                <option value="minmax">MinMaxScaler ([0, 1])</option>
                <option value="none">None (leave raw scale)</option>
              </select>
            </label>

            <label className="block">
              <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>
                Categorical imputation
              </span>
              <select
                value={options.categorical_impute}
                onChange={(e) =>
                  onChangeOptions({
                    ...options,
                    categorical_impute: e.target.value as PreprocessingOptions['categorical_impute'],
                  })
                }
                className="w-full rounded-md border px-2.5 py-1.5"
                style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
              >
                <option value="most_frequent">Most frequent category</option>
                <option value="constant">Constant token ("{options.categorical_constant_fill}")</option>
              </select>
            </label>

            <label className="block">
              <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>
                Categorical encoding
              </span>
              <select
                value={options.categorical_encoding}
                onChange={(e) =>
                  onChangeOptions({
                    ...options,
                    categorical_encoding: e.target.value as PreprocessingOptions['categorical_encoding'],
                  })
                }
                className="w-full rounded-md border px-2.5 py-1.5"
                style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
              >
                <option value="onehot">One-Hot (handle_unknown="ignore")</option>
                <option value="ordinal">Ordinal (unknown → -1)</option>
              </select>
            </label>

            <div className="pt-2 border-t space-y-2.5" style={{ borderColor: 'var(--border)' }}>
              <label className="flex items-start gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={options.outlier_strategy === 'clip_iqr'}
                  onChange={(e) =>
                    onChangeOptions({
                      ...options,
                      outlier_strategy: e.target.checked ? 'clip_iqr' : 'none',
                    })
                  }
                  className="mt-0.5"
                />
                <span>
                  <span className="font-medium block" style={{ color: 'var(--text)' }}>
                    Clip numeric outliers (IQR)
                  </span>
                  <span className="text-[11.5px]" style={{ color: 'var(--text-muted)' }}>
                    Off by default. Bounds are fit per training fold without deleting rows.
                  </span>
                </span>
              </label>

              <label className="flex items-start gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={options.drop_duplicates}
                  onChange={(e) =>
                    onChangeOptions({ ...options, drop_duplicates: e.target.checked })
                  }
                  className="mt-0.5"
                />
                <span>
                  <span className="font-medium block" style={{ color: 'var(--text)' }}>
                    Remove exact duplicate rows
                  </span>
                  <span className="text-[11.5px]" style={{ color: 'var(--text-muted)' }}>
                    {profile.duplicate_row_count} duplicate row(s) detected.
                  </span>
                </span>
              </label>
            </div>
          </div>

          <div className="pt-3 border-t" style={{ borderColor: 'var(--border)' }}>
            <div className="text-[12px] font-semibold mb-2" style={{ color: 'var(--text)' }}>
              Include / exclude columns
            </div>
            <div className="space-y-1 max-h-56 overflow-y-auto pr-1">
              {profile.columns.map((c) => {
                const isTarget = c.name === targetColumn
                const isExcluded = excludedFeatures.includes(c.name)
                return (
                  <label
                    key={c.name}
                    className={`flex items-center justify-between gap-2 px-2 py-1 rounded text-[12px] ${
                      isTarget ? 'opacity-70' : 'cursor-pointer hover:opacity-90'
                    }`}
                    style={{
                      backgroundColor: isTarget ? 'var(--accent-soft)' : 'transparent',
                    }}
                  >
                    <span className="flex items-center gap-2 min-w-0">
                      <input
                        type="checkbox"
                        disabled={isTarget}
                        checked={isTarget || !isExcluded}
                        onChange={() => toggleExcluded(c.name)}
                      />
                      <span className="font-mono-code truncate" style={{ color: 'var(--text)' }}>
                        {c.name}
                      </span>
                    </span>
                    {isTarget ? (
                      <Badge tone="accent">target</Badge>
                    ) : isExcluded ? (
                      <Badge tone="neutral">excl.</Badge>
                    ) : null}
                  </label>
                )
              })}
            </div>
          </div>
        </Panel>

        {/* Center: before/after preview */}
        <div className="xl:col-span-6 space-y-4">
          {preview && (
            <div className="grid grid-cols-3 gap-3">
              <Panel className="px-3.5 py-2.5 tabular-nums">
                <div className="text-[11px]" style={{ color: 'var(--text-muted)' }}>Rows</div>
                <div className="text-[15px] font-semibold" style={{ color: 'var(--text)' }}>
                  {preview.rows_before} → {preview.rows_after}
                </div>
              </Panel>
              <Panel className="px-3.5 py-2.5 tabular-nums">
                <div className="text-[11px]" style={{ color: 'var(--text-muted)' }}>Missing cells</div>
                <div className="text-[15px] font-semibold" style={{ color: 'var(--text)' }}>
                  {preview.missing_cells_before} → {preview.missing_cells_after}
                </div>
              </Panel>
              <Panel className="px-3.5 py-2.5 tabular-nums">
                <div className="text-[11px]" style={{ color: 'var(--text-muted)' }}>Features kept</div>
                <div className="text-[15px] font-semibold" style={{ color: 'var(--text)' }}>
                  {preview.included_feature_count} kept · {preview.excluded_feature_count} excl.
                </div>
              </Panel>
            </div>
          )}

          <Panel className="overflow-hidden">
            <div
              className="flex items-center justify-between px-4 py-2.5 border-b"
              style={{ borderColor: 'var(--border)' }}
            >
              <div className="text-[13px] font-semibold" style={{ color: 'var(--text)' }}>
                Preview ({loading ? 'updating…' : 'first 10 rows'})
              </div>
              <div
                className="inline-flex rounded-md border p-0.5 text-[12px]"
                style={{ borderColor: 'var(--border)', backgroundColor: 'var(--surface-subtle)' }}
              >
                {(['after', 'before'] as const).map((m) => (
                  <button
                    key={m}
                    onClick={() => setViewMode(m)}
                    className="px-2.5 py-1 rounded font-medium cursor-pointer"
                    style={{
                      backgroundColor: viewMode === m ? 'var(--surface)' : 'transparent',
                      color: viewMode === m ? 'var(--text)' : 'var(--text-muted)',
                    }}
                  >
                    {m === 'after' ? 'After (proposed)' : 'Before (raw)'}
                  </button>
                ))}
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-[12px] tabular-nums">
                <thead>
                  <tr style={{ backgroundColor: 'var(--surface-subtle)' }}>
                    {previewCols.map((c) => (
                      <th
                        key={c}
                        className="px-3 py-2 font-mono-code font-medium border-b whitespace-nowrap"
                        style={{ borderColor: 'var(--border)', color: 'var(--text)' }}
                      >
                        {c}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rowsToShow.map((row, idx) => (
                    <tr key={idx} className="border-b last:border-b-0" style={{ borderColor: 'var(--border)' }}>
                      {previewCols.map((c) => {
                        const v = row[c]
                        const isNull = v === null || v === undefined || v === ''
                        return (
                          <td
                            key={c}
                            className="px-3 py-1.5 whitespace-nowrap"
                            style={{ color: isNull ? 'var(--warning)' : 'var(--text-secondary)' }}
                          >
                            {isNull ? 'null' : String(v)}
                          </td>
                        )
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>

          <Panel className="overflow-hidden">
            <div className="px-4 py-2.5 border-b text-[13px] font-semibold" style={{ borderColor: 'var(--border)', color: 'var(--text)' }}>
              Per-column plan
            </div>
            <div className="overflow-x-auto max-h-64 overflow-y-auto">
              <table className="w-full text-left border-collapse text-[12px] tabular-nums">
                <thead>
                  <tr style={{ backgroundColor: 'var(--surface-subtle)' }}>
                    <th className="px-3 py-2 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Column</th>
                    <th className="px-3 py-2 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Role</th>
                    <th className="px-3 py-2 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Missing</th>
                    <th className="px-3 py-2 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Proposed steps</th>
                  </tr>
                </thead>
                <tbody>
                  {(preview?.columns ?? []).map((col) => (
                    <tr key={col.column} className="border-b last:border-b-0" style={{ borderColor: 'var(--border)' }}>
                      <td className="px-3 py-2 font-mono-code" style={{ color: 'var(--text)' }}>{col.column}</td>
                      <td className="px-3 py-2">
                        <Badge tone={col.role === 'target' ? 'accent' : col.role === 'excluded' ? 'neutral' : 'success'}>
                          {col.role}
                        </Badge>
                      </td>
                      <td className="px-3 py-2" style={{ color: 'var(--text-secondary)' }}>
                        {col.missing_before} → {col.missing_after}
                      </td>
                      <td className="px-3 py-2" style={{ color: 'var(--text-secondary)' }}>
                        {col.steps.join(' · ')}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
        </div>

        {/* Right: explanation panel */}
        <Panel className="xl:col-span-3 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-[13.5px] font-semibold" style={{ color: 'var(--text)' }}>
              Why these steps?
            </h3>
            <Badge tone="warning">proposed</Badge>
          </div>
          <AlertBox tone="info">
            These operations are <strong>proposed</strong>, not yet applied. During model training, every learned transform (imputation, scaling, encoding, clipping) is fitted strictly inside each cross-validation training fold to prevent data leakage.
          </AlertBox>
          <div className="space-y-2.5">
            {(preview?.explanation_events ?? []).map((ev, i) => (
              <div
                key={i}
                className="rounded-md border p-3 text-[12.5px]"
                style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)' }}
              >
                <div className="flex items-center justify-between gap-2 mb-1">
                  <span className="font-semibold" style={{ color: 'var(--text)' }}>
                    {ev.title}
                  </span>
                  <Badge tone={ev.status === 'skipped' ? 'neutral' : 'warning'}>{ev.status}</Badge>
                </div>
                <p style={{ color: 'var(--text-secondary)' }}>{ev.detail}</p>
              </div>
            ))}
          </div>
        </Panel>
      </div>
    </div>
  )
}
