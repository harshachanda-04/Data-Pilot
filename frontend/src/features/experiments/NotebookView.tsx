import React, { useEffect, useMemo, useState } from 'react'
import { BookOpen, Check, Copy, Download, Terminal } from 'lucide-react'
import { AlertBox, Badge, Button, EmptyState, Panel, SectionHeader } from '../../components/ui'
import { api, ApiError } from '../../lib/api'
import type { ExperimentResponse, NotebookResponse } from '../../types/api'

interface NotebookViewProps {
  /** When provided, shows the notebook for this specific experiment. */
  experiment?: ExperimentResponse | null
  /** When provided without a locked experiment, lets the user pick any completed experiment. */
  experiments?: ExperimentResponse[]
}

const LOCAL_COMMANDS: { label: string; cmd: string }[] = [
  {
    label: 'Generate synthetic sample datasets',
    cmd: '.\\backend\\.venv\\Scripts\\python.exe scripts\\create_sample_data.py',
  },
  {
    label: 'Install backend dependencies (uv + Python 3.12)',
    cmd: 'uv venv backend\\.venv --python 3.12\nuv pip install --python backend\\.venv\\Scripts\\python.exe fastapi uvicorn python-multipart pandas numpy scikit-learn openpyxl pydantic pytest httpx joblib',
  },
  {
    label: 'Start backend API server',
    cmd: 'cd backend\n.\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8010 --reload',
  },
  {
    label: 'Install & start frontend dev server',
    cmd: 'cd frontend\nnpm install\n$env:VITE_API_TARGET="http://127.0.0.1:8010"\nnpm run dev -- --host 127.0.0.1 --port 5174 --strictPort',
  },
  {
    label: 'Run backend test suite',
    cmd: 'cd backend\n.\\.venv\\Scripts\\python.exe -m pytest -v',
  },
  {
    label: 'Type-check & build frontend production bundle',
    cmd: 'cd frontend\nnpm run build',
  },
]

function CopyBtn({ text, label = 'Copy' }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false)
  return (
    <Button
      size="sm"
      variant="secondary"
      onClick={() => {
        void navigator.clipboard?.writeText(text).then(() => {
          setCopied(true)
          setTimeout(() => setCopied(false), 1600)
        })
      }}
    >
      {copied ? <Check size={13} /> : <Copy size={13} />}
      {copied ? 'Copied' : label}
    </Button>
  )
}

export const NotebookView: React.FC<NotebookViewProps> = ({ experiment, experiments = [] }) => {
  const completedList = useMemo(
    () => (experiment ? [experiment] : experiments.filter((e) => e.status === 'COMPLETED')),
    [experiment, experiments],
  )
  const [selectedId, setSelectedId] = useState<string>(
    experiment?.experiment_id ?? completedList[0]?.experiment_id ?? '',
  )
  const [data, setData] = useState<NotebookResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (experiment) {
      setSelectedId(experiment.experiment_id)
    } else if (!selectedId && completedList.length > 0) {
      setSelectedId(completedList[0].experiment_id)
    }
  }, [experiment?.experiment_id, completedList.length])

  useEffect(() => {
    if (!selectedId) {
      setData(null)
      return
    }
    let active = true
    setLoading(true)
    setError(null)
    api
      .getNotebook(selectedId)
      .then((res) => {
        if (active) setData(res)
      })
      .catch((err) => {
        if (active) setError(err instanceof ApiError ? err.message : 'Failed to load notebook.')
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [selectedId])

  const allCode = useMemo(() => {
    if (!data) return ''
    return data.notebook.cells
      .filter((c) => c.cell_type === 'code')
      .map((c) => c.source.join(''))
      .join('\n\n# ------------------------------------------------------------\n\n')
  }, [data])

  return (
    <div className="space-y-5">
      <SectionHeader
        title="Notebooks & commands used"
        subtitle="Inspect and copy every shell command, package install, preprocessing step, model CV loop, and export as a standalone Jupyter notebook (.ipynb)."
        action={
          data && (
            <div className="flex flex-wrap items-center gap-2">
              <CopyBtn text={allCode} label="Copy all code" />
              <a
                href={api.notebookDownloadUrl(data.experiment_id)}
                download={data.filename}
                className="dp-btn dp-btn-primary inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-[12.5px] font-medium"
                style={{
                  backgroundColor: 'var(--primary-bg)',
                  borderColor: 'var(--primary-bg)',
                  color: 'var(--primary-ink)',
                }}
              >
                <Download size={14} /> Download .ipynb
              </a>
            </div>
          )
        }
      />

      {/* Exact local CLI commands card */}
      <Panel className="p-5 space-y-3">
        <div className="flex items-center gap-2 text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>
          <Terminal size={16} style={{ color: 'var(--accent)' }} />
          Project CLI commands (Windows PowerShell)
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
          {LOCAL_COMMANDS.map((item) => (
            <div
              key={item.label}
              className="rounded-lg border p-3 space-y-2"
              style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)' }}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-[12px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                  {item.label}
                </span>
                <CopyBtn text={item.cmd} label="Copy" />
              </div>
              <pre
                className="m-0 font-mono-code text-[11.5px] overflow-x-auto leading-relaxed"
                style={{ color: 'var(--text)' }}
              >
                {item.cmd}
              </pre>
            </div>
          ))}
        </div>
      </Panel>

      {/* Experiment notebook picker (when viewing global "Notebooks" page) */}
      {!experiment && completedList.length > 0 && (
        <Panel className="p-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5">
            <span className="text-[13px] font-medium" style={{ color: 'var(--text-secondary)' }}>
              Experiment notebook:
            </span>
            <select
              value={selectedId}
              onChange={(e) => setSelectedId(e.target.value)}
              className="rounded-lg border px-3 py-1.5 text-[13px] font-mono-code"
              style={{
                backgroundColor: 'var(--surface-subtle)',
                borderColor: 'var(--border-strong)',
                color: 'var(--text)',
              }}
            >
              {completedList.map((e) => (
                <option key={e.experiment_id} value={e.experiment_id}>
                  {e.experiment_id} — {e.dataset_filename} ({e.config.target_column} · {e.config.task_type})
                </option>
              ))}
            </select>
          </div>
          {data && (
            <div className="flex items-center gap-2 text-[12px]" style={{ color: 'var(--text-muted)' }}>
              <Badge tone="accent" mono>
                {data.filename}
              </Badge>
              <span>{data.notebook.cells.filter((c) => c.cell_type === 'code').length} code cells</span>
            </div>
          )}
        </Panel>
      )}

      {error && <AlertBox tone="error">{error}</AlertBox>}

      {!selectedId ? (
        <EmptyState
          icon={<BookOpen size={20} />}
          title="No experiment notebooks yet"
          description="Run any classification or regression experiment to generate a standalone, reproducible Jupyter notebook (.ipynb) containing every exact command, transform, and model used."
        />
      ) : loading ? (
        <Panel className="p-8 text-center text-[13px]">
          <span style={{ color: 'var(--text-muted)' }}>Generating notebook cells…</span>
        </Panel>
      ) : (
        data && (
          <div className="space-y-3">
            {data.notebook.cells.map((cell, idx) => {
              const text = cell.source.join('')
              if (cell.cell_type === 'markdown') {
                return (
                  <div
                    key={idx}
                    className="rounded-xl border px-4 py-3 text-[13px] leading-relaxed"
                    style={{
                      backgroundColor: 'var(--surface)',
                      borderColor: 'var(--border)',
                      color: 'var(--text-secondary)',
                    }}
                  >
                    <pre className="m-0 whitespace-pre-wrap font-sans">{text}</pre>
                  </div>
                )
              }
              return (
                <Panel key={idx} className="overflow-hidden">
                  <div
                    className="flex items-center justify-between px-3.5 py-2 border-b text-[11.5px]"
                    style={{
                      backgroundColor: 'var(--surface-subtle)',
                      borderColor: 'var(--border)',
                      color: 'var(--text-muted)',
                    }}
                  >
                    <span className="font-mono-code font-medium">In [{idx}] · Python</span>
                    <CopyBtn text={text} label="Copy cell" />
                  </div>
                  <pre
                    className="m-0 p-4 font-mono-code text-[12px] overflow-x-auto leading-relaxed"
                    style={{ backgroundColor: 'var(--surface)', color: 'var(--text)' }}
                  >
                    {text}
                  </pre>
                </Panel>
              )
            })}
          </div>
        )
      )}
    </div>
  )
}
