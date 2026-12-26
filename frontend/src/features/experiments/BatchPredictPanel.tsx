import React, { useRef, useState } from 'react'
import { Download, Play, Upload } from 'lucide-react'
import { AlertBox, Badge, Button, Panel } from '../../components/ui'
import { api, ApiError } from '../../lib/api'
import type { BatchInspectResponse, BatchPredictResponse, ExperimentResponse } from '../../types/api'

interface BatchPredictPanelProps {
  experiment: ExperimentResponse
}

export const BatchPredictPanel: React.FC<BatchPredictPanelProps> = ({ experiment }) => {
  const inputRef = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null)
  const [inspect, setInspect] = useState<BatchInspectResponse | null>(null)
  const [mapping, setMapping] = useState<Record<string, string>>({})
  const [idColumn, setIdColumn] = useState('')
  const [result, setResult] = useState<BatchPredictResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<{ message: string; hint?: string } | null>(null)

  async function handleFile(picked: File | undefined) {
    if (!picked) return
    setFile(picked)
    setResult(null)
    setError(null)
    setLoading(true)
    try {
      const info = await api.inspectBatch(experiment.experiment_id, picked)
      setInspect(info)
      const autoMap: Record<string, string> = {}
      info.matched_columns.forEach((c) => {
        autoMap[c] = c
      })
      setMapping(autoMap)
    } catch (err) {
      setError({
        message: err instanceof ApiError ? err.message : 'Schema inspection failed.',
        hint: err instanceof ApiError ? err.hint : undefined,
      })
      setInspect(null)
    } finally {
      setLoading(false)
    }
  }

  async function handleRun() {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const res = await api.runBatchPredict(experiment.experiment_id, file, mapping, idColumn || undefined)
      setResult(res)
    } catch (err) {
      setError({
        message: err instanceof ApiError ? err.message : 'Batch prediction failed.',
        hint: err instanceof ApiError ? err.hint : undefined,
      })
    } finally {
      setLoading(false)
    }
  }

  const allMapped = inspect
    ? inspect.expected_features.every((f) => Boolean(mapping[f]))
    : false

  return (
    <div className="space-y-4">
      <Panel className="p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>
              Batch CSV / XLSX prediction
            </h3>
            <p className="text-[12.5px]" style={{ color: 'var(--text-secondary)' }}>
              Runs strictly on the saved fitted pipeline without retraining. Validates schema and maps renamed columns explicitly.
            </p>
          </div>
          <Button size="sm" variant="secondary" onClick={() => inputRef.current?.click()}>
            <Upload size={14} /> {file ? file.name : 'Choose batch file'}
          </Button>
          <input
            ref={inputRef}
            type="file"
            accept=".csv,.xlsx"
            className="hidden"
            onChange={(e) => void handleFile(e.target.files?.[0])}
          />
        </div>

        {inspect && (
          <div className="space-y-3 pt-2 border-t" style={{ borderColor: 'var(--border)' }}>
            <div className="flex flex-wrap gap-2 text-[12px] tabular-nums">
              <Badge tone="neutral">{inspect.row_count.toLocaleString()} rows</Badge>
              <Badge tone="success">{inspect.matched_columns.length} matched</Badge>
              <Badge tone={inspect.missing_columns.length > 0 ? 'warning' : 'success'}>
                {inspect.missing_columns.length} missing
              </Badge>
              <Badge tone="neutral">{inspect.extra_columns.length} extra (preserved)</Badge>
            </div>

            {inspect.missing_columns.length > 0 && (
              <div className="space-y-2">
                <div className="text-[12.5px] font-semibold" style={{ color: 'var(--warning)' }}>
                  Map missing required features to incoming columns:
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                  {inspect.missing_columns.map((feat) => (
                    <label key={feat} className="flex items-center justify-between gap-2 text-[12px]">
                      <span className="font-mono-code" style={{ color: 'var(--text)' }}>{feat}</span>
                      <select
                        value={mapping[feat] ?? ''}
                        onChange={(e) => setMapping((prev) => ({ ...prev, [feat]: e.target.value }))}
                        className="rounded-md border px-2 py-1 font-mono-code max-w-[200px]"
                        style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
                      >
                        <option value="">— Select source —</option>
                        {inspect.incoming_columns.map((col) => (
                          <option key={col} value={col}>{col}</option>
                        ))}
                      </select>
                    </label>
                  ))}
                </div>
              </div>
            )}

            <div className="flex flex-wrap items-end gap-3 pt-1">
              <label className="text-[12px]">
                <span className="font-medium block mb-1" style={{ color: 'var(--text-secondary)' }}>
                  Optional row ID column (placed first)
                </span>
                <select
                  value={idColumn}
                  onChange={(e) => setIdColumn(e.target.value)}
                  className="rounded-md border px-2.5 py-1.5 font-mono-code"
                  style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
                >
                  <option value="">— None —</option>
                  {inspect.incoming_columns.map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </label>
              <Button variant="primary" disabled={loading || !allMapped} onClick={() => void handleRun()}>
                <Play size={14} /> {loading ? 'Predicting…' : 'Generate batch predictions'}
              </Button>
            </div>
          </div>
        )}

        {error && (
          <AlertBox tone="error" title={error.message}>
            {error.hint || 'Check the batch file and column mapping.'}
          </AlertBox>
        )}
      </Panel>

      {result && (
        <Panel className="overflow-hidden">
          <div className="px-4 py-3 border-b flex flex-wrap items-center justify-between gap-2" style={{ borderColor: 'var(--border)' }}>
            <div>
              <div className="text-[13.5px] font-semibold" style={{ color: 'var(--text)' }}>
                Generated {result.row_count.toLocaleString()} predictions
              </div>
              <div className="text-[12px] font-mono-code" style={{ color: 'var(--text-muted)' }}>
                {JSON.stringify(result.summary)}
              </div>
            </div>
            <a
              href={api.resolveUrl(result.download_url)}
              download={result.filename}
              className="dp-btn dp-btn-primary inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-[12px] font-medium"
              style={{ backgroundColor: 'var(--primary-bg)', borderColor: 'var(--primary-bg)', color: 'var(--primary-ink)' }}
            >
              <Download size={13} /> Download {result.filename}
            </a>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-[12px] tabular-nums">
              <thead>
                <tr style={{ backgroundColor: 'var(--surface-subtle)' }}>
                  {result.columns.map((c) => (
                    <th
                      key={c}
                      className="px-3 py-2 border-b font-mono-code font-medium whitespace-nowrap"
                      style={{
                        borderColor: 'var(--border)',
                        color: c === result.prediction_column ? 'var(--accent-strong)' : 'var(--text)',
                      }}
                    >
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {result.preview_rows.map((r, i) => (
                  <tr key={i} className="border-b last:border-b-0" style={{ borderColor: 'var(--border)' }}>
                    {result.columns.map((c) => (
                      <td
                        key={c}
                        className="px-3 py-1.5 whitespace-nowrap"
                        style={{
                          color: c === result.prediction_column ? 'var(--text)' : 'var(--text-secondary)',
                          fontWeight: c === result.prediction_column ? 600 : 400,
                        }}
                      >
                        {r[c] === null ? 'null' : String(r[c])}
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
