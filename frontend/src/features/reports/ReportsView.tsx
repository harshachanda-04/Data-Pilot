import React from 'react'
import { BookOpen, Download, FileBarChart, Printer } from 'lucide-react'
import { Badge, Button, EmptyState, Panel, SectionHeader } from '../../components/ui'
import { api, formatBytes, formatMetric, formatRelativeDate } from '../../lib/api'
import type { ExperimentResponse } from '../../types/api'

interface ReportsViewProps {
  experiments: ExperimentResponse[]
  onOpenExperiment: (id: string) => void
}

export const ReportsView: React.FC<ReportsViewProps> = ({ experiments, onOpenExperiment }) => {
  const completed = experiments.filter((e) => e.status === 'COMPLETED')

  return (
    <div className="space-y-5">
      <SectionHeader
        title="Reports & export center"
        subtitle="Download standalone HTML evaluation reports, printable PDF summaries, fitted pipelines, manifests, and notebooks."
        action={
          <Button size="sm" variant="secondary" onClick={() => window.print()}>
            <Printer size={14} /> Print / Save as PDF
          </Button>
        }
      />

      {completed.length === 0 ? (
        <EmptyState
          icon={<FileBarChart size={20} />}
          title="No experiment reports yet"
          description="Complete an experiment to automatically generate its cleaned dataset CSV, fitted pipeline, JSON manifest, HTML evaluation report, and Jupyter notebook."
        />
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {completed.map((exp) => {
            const winner = exp.models.find((m) => m.selected)
            const reportArt = exp.artifacts.find((a) => a.kind === 'report')
            const pipeArt = exp.artifacts.find((a) => a.kind === 'pipeline')
            const csvArt = exp.artifacts.find((a) => a.kind === 'cleaned_dataset')
            const manifestArt = exp.artifacts.find((a) => a.kind === 'manifest')
            return (
              <Panel key={exp.experiment_id} interactive className="p-5 flex flex-col gap-3.5">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <button
                      onClick={() => onOpenExperiment(exp.experiment_id)}
                      className="text-[14.5px] font-semibold hover:underline cursor-pointer truncate block text-left"
                      style={{ color: 'var(--text)' }}
                    >
                      {exp.dataset_filename} →{' '}
                      <span className="font-mono-code" style={{ color: 'var(--accent)' }}>
                        {exp.config.target_column}
                      </span>
                    </button>
                    <div className="text-[12px] mt-0.5 tabular-nums" style={{ color: 'var(--text-muted)' }}>
                      <span className="font-mono-code">{exp.experiment_id}</span> · {formatRelativeDate(exp.created_at)}
                    </div>
                  </div>
                  <Badge tone="success">{exp.config.task_type}</Badge>
                </div>

                <div
                  className="rounded-lg border px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-[12.5px] tabular-nums"
                  style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)' }}
                >
                  <div>
                    <span style={{ color: 'var(--text-muted)' }}>Best observed (CV): </span>
                    <strong style={{ color: 'var(--text)' }}>{winner?.display_name ?? '—'}</strong>
                  </div>
                  <div className="font-mono-code" style={{ color: 'var(--accent)' }}>
                    {exp.primary_metric} = {formatMetric(winner?.validation_metrics[exp.primary_metric]?.value)}
                  </div>
                </div>

                <div className="flex flex-wrap gap-2 mt-auto">
                  <a
                    href={`/api/v1/experiments/${exp.experiment_id}/dashboard`}
                    target="_blank"
                    rel="noreferrer"
                    className="dp-btn dp-btn-primary inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-[12px] font-medium"
                    style={{ backgroundColor: 'var(--primary-bg)', borderColor: 'var(--primary-bg)', color: 'var(--primary-ink)' }}
                  >
                    <FileBarChart size={13} /> Open Dashboard
                  </a>
                  {reportArt && (
                    <a
                      href={api.downloadUrl(reportArt.artifact_id)}
                      download={reportArt.filename}
                      className="dp-btn dp-btn-secondary inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[12px] font-medium"
                      style={{ backgroundColor: 'var(--surface)', borderColor: 'var(--border-strong)', color: 'var(--text)' }}
                    >
                      <Download size={13} /> HTML ({formatBytes(reportArt.size_bytes)})
                    </a>
                  )}
                  <a
                    href={api.notebookDownloadUrl(exp.experiment_id)}
                    download={`datapilot_${exp.experiment_id}_notebook.ipynb`}
                    className="dp-btn dp-btn-secondary inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[12px] font-medium"
                    style={{ backgroundColor: 'var(--surface)', borderColor: 'var(--border-strong)', color: 'var(--text)' }}
                  >
                    <BookOpen size={13} /> Notebook (.ipynb)
                  </a>
                  {pipeArt && (
                    <a
                      href={api.downloadUrl(pipeArt.artifact_id)}
                      download={pipeArt.filename}
                      className="dp-btn dp-btn-secondary inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[12px] font-medium"
                      style={{ backgroundColor: 'var(--surface)', borderColor: 'var(--border-strong)', color: 'var(--text)' }}
                    >
                      <Download size={13} /> Pipeline (.joblib)
                    </a>
                  )}
                  {csvArt && (
                    <a
                      href={api.downloadUrl(csvArt.artifact_id)}
                      download={csvArt.filename}
                      className="dp-btn dp-btn-secondary inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[12px] font-medium"
                      style={{ backgroundColor: 'var(--surface)', borderColor: 'var(--border-strong)', color: 'var(--text)' }}
                    >
                      <Download size={13} /> CSV
                    </a>
                  )}
                  {manifestArt && (
                    <a
                      href={api.downloadUrl(manifestArt.artifact_id)}
                      download={manifestArt.filename}
                      className="dp-btn dp-btn-secondary inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[12px] font-medium"
                      style={{ backgroundColor: 'var(--surface)', borderColor: 'var(--border-strong)', color: 'var(--text)' }}
                    >
                      <Download size={13} /> JSON
                    </a>
                  )}
                </div>
              </Panel>
            )
          })}
        </div>
      )}
    </div>
  )
}
