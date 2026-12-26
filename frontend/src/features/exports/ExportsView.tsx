import React, { useState } from 'react'
import { BookOpen, Check, Copy, Download, FileCode, FileJson, FileSpreadsheet, ShieldAlert, Table } from 'lucide-react'
import { AlertBox, Badge, Button, EmptyState, Panel, SectionHeader } from '../../components/ui'
import { api, formatBytes } from '../../lib/api'
import type { ArtifactInfo, ExperimentResponse } from '../../types/api'

interface ExportsViewProps {
  experiment: ExperimentResponse | null
}

const KIND_META: Record<ArtifactInfo['kind'], { label: string; icon: React.ReactNode }> = {
  cleaned_dataset: { label: 'Cleaned Dataset (CSV)', icon: <Table size={18} /> },
  pipeline: { label: 'Fitted Pipeline (.joblib)', icon: <FileCode size={18} /> },
  manifest: { label: 'Experiment Manifest (JSON)', icon: <FileJson size={18} /> },
  report: { label: 'Summary Report (HTML)', icon: <FileSpreadsheet size={18} /> },
}

export const ExportsView: React.FC<ExportsViewProps> = ({ experiment }) => {
  const [copied, setCopied] = useState(false)

  if (!experiment) {
    return (
      <EmptyState
        icon={<Download size={20} />}
        title="No exports yet"
        description="Complete an experiment first to generate a cleaned dataset CSV, complete fitted pipeline, manifest JSON, and HTML report."
      />
    )
  }

  const pipelineArt = experiment.artifacts.find((a) => a.kind === 'pipeline')
  const snippet = `import joblib
import pandas as pd

# Load the trusted pipeline exported by DataPilot AI
pipeline = joblib.load("${pipelineArt?.filename ?? 'pipeline.joblib'}")

# Pass raw rows with the original feature schema (no manual scaling/encoding needed)
new_rows = pd.read_csv("new_input_rows.csv")
predictions = pipeline.predict(new_rows)
print(predictions)`

  function copySnippet() {
    navigator.clipboard?.writeText(snippet).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 1800)
    })
  }

  return (
    <div className="space-y-5">
      <SectionHeader
        title="Reproducible exports"
        subtitle={`Artifacts generated for experiment ${experiment.experiment_id} (dataset fingerprint ${experiment.dataset_fingerprint.slice(0, 12)}…).`}
      />

      <AlertBox tone="warning" title="Security notice for model artifacts">
        <div className="flex items-start gap-2">
          <ShieldAlert size={16} className="shrink-0 mt-0.5" />
          <span>
            Python <code>pickle</code>/<code>joblib</code> files are executable serialization formats. Only load exported pipeline artifacts that you generated yourself or received from a trusted source.
          </span>
        </div>
      </AlertBox>

      {experiment.artifacts.length === 0 ? (
        <EmptyState
          icon={<Download size={20} />}
          title="Artifacts not generated"
          description={
            experiment.status === 'COMPLETED'
              ? 'No artifacts were recorded for this run.'
              : 'Wait for the experiment to finish completing before downloading exports.'
          }
        />
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {experiment.artifacts.map((art) => {
            const meta = KIND_META[art.kind]
            return (
              <Panel key={art.artifact_id} className="p-4 flex flex-col gap-3">
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <div
                      className="flex h-9 w-9 items-center justify-center rounded-md border"
                      style={{
                        backgroundColor: 'var(--accent-soft)',
                        borderColor: 'var(--accent-border)',
                        color: 'var(--accent)',
                      }}
                    >
                      {meta.icon}
                    </div>
                    <div>
                      <div className="text-[14px] font-semibold" style={{ color: 'var(--text)' }}>
                        {meta.label}
                      </div>
                      <div className="font-mono-code text-[11.5px]" style={{ color: 'var(--text-muted)' }}>
                        {art.filename}
                      </div>
                    </div>
                  </div>
                  <Badge mono>{formatBytes(art.size_bytes)}</Badge>
                </div>

                <p className="text-[12.5px]" style={{ color: 'var(--text-secondary)' }}>
                  {art.description}
                </p>

                {art.warning && (
                  <div
                    className="text-[11.5px] rounded px-2.5 py-1.5"
                    style={{ backgroundColor: 'var(--warning-soft)', color: 'var(--warning)' }}
                  >
                    {art.warning}
                  </div>
                )}

                <div className="mt-auto pt-1">
                  <a
                    href={api.downloadUrl(art.artifact_id)}
                    download={art.filename}
                    className="inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-[12.5px] font-medium"
                    style={{
                      backgroundColor: 'var(--primary-bg)',
                      borderColor: 'var(--primary-bg)',
                      color: 'var(--primary-ink)',
                    }}
                  >
                    <Download size={14} /> Download
                  </a>
                </div>
              </Panel>
            )
          })}

          {experiment.status === 'COMPLETED' && (
            <Panel className="p-4 flex flex-col gap-3">
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <div
                    className="flex h-9 w-9 items-center justify-center rounded-md border"
                    style={{
                      backgroundColor: 'var(--accent-soft)',
                      borderColor: 'var(--accent-border)',
                      color: 'var(--accent)',
                    }}
                  >
                    <BookOpen size={18} />
                  </div>
                  <div>
                    <div className="text-[14px] font-semibold" style={{ color: 'var(--text)' }}>
                      Jupyter Notebook (.ipynb)
                    </div>
                    <div className="font-mono-code text-[11.5px]" style={{ color: 'var(--text-muted)' }}>
                      datapilot_{experiment.experiment_id}_notebook.ipynb
                    </div>
                  </div>
                </div>
                <Badge tone="accent" mono>standalone</Badge>
              </div>
              <p className="text-[12.5px]" style={{ color: 'var(--text-secondary)' }}>
                Runnable Python notebook containing pinned pip install, preprocessing helpers, CV loop, holdout evaluation, and recorded event log.
              </p>
              <div className="mt-auto pt-1">
                <a
                  href={api.notebookDownloadUrl(experiment.experiment_id)}
                  download={`datapilot_${experiment.experiment_id}_notebook.ipynb`}
                  className="inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-[12.5px] font-medium"
                  style={{
                    backgroundColor: 'var(--primary-bg)',
                    borderColor: 'var(--primary-bg)',
                    color: 'var(--primary-ink)',
                  }}
                >
                  <Download size={14} /> Download
                </a>
              </div>
            </Panel>
          )}
        </div>
      )}

      {pipelineArt && (
        <Panel className="p-4 space-y-2.5">
          <div className="flex items-center justify-between">
            <h3 className="text-[14px] font-semibold" style={{ color: 'var(--text)' }}>
              Run inference on raw input rows
            </h3>
            <Button size="sm" variant="secondary" onClick={copySnippet}>
              {copied ? <Check size={14} /> : <Copy size={14} />}
              {copied ? 'Copied' : 'Copy snippet'}
            </Button>
          </div>
          <pre
            className="rounded-md border p-3.5 text-[12px] font-mono-code overflow-x-auto m-0"
            style={{
              backgroundColor: 'var(--surface-subtle)',
              borderColor: 'var(--border)',
              color: 'var(--text-secondary)',
            }}
          >
            {snippet}
          </pre>
        </Panel>
      )}
    </div>
  )
}
