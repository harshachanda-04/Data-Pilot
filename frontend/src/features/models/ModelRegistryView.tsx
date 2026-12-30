import React, { useEffect, useState } from 'react'
import { Boxes, Download, Trash2 } from 'lucide-react'
import { Badge, Button, EmptyState, Panel, SectionHeader } from '../../components/ui'
import { api, formatMetric, formatRelativeDate } from '../../lib/api'
import type { ModelStage, RegistryFamily } from '../../types/api'

interface ModelRegistryViewProps {
  onOpenExperiment: (id: string) => void
}

const STAGE_TONE: Record<ModelStage, 'neutral' | 'accent' | 'success' | 'warning'> = {
  candidate: 'neutral',
  staging: 'warning',
  production: 'success',
  archived: 'neutral',
}

export const ModelRegistryView: React.FC<ModelRegistryViewProps> = ({ onOpenExperiment }) => {
  const [families, setFamilies] = useState<RegistryFamily[]>([])
  const [loading, setLoading] = useState(true)

  async function refresh() {
    setLoading(true)
    try {
      setFamilies(await api.listRegistry())
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void refresh()
  }, [])

  async function changeStage(modelId: string, version: number, stage: ModelStage) {
    await api.updateModelStage(modelId, version, stage)
    void refresh()
  }

  async function removeFamily(modelId: string) {
    await api.deleteRegisteredModel(modelId)
    void refresh()
  }

  return (
    <div className="space-y-5">
      <SectionHeader
        title="Model Registry"
        subtitle="Immutable versioned models promoted from completed experiments. Promoting a version to production archives the previous production version."
      />

      {loading ? (
        <Panel className="p-6 text-center text-[13px]"><span style={{ color: 'var(--text-muted)' }}>Loading registry…</span></Panel>
      ) : families.length === 0 ? (
        <EmptyState
          icon={<Boxes size={18} />}
          title="No models registered yet"
          description="Open any completed experiment and click Register model to track immutable versions (v1, v2, …) and promote a production candidate."
        />
      ) : (
        <div className="space-y-4">
          {families.map((fam) => (
            <Panel key={fam.model_id} className="overflow-hidden">
              <div className="px-4 py-3 border-b flex flex-wrap items-center justify-between gap-2" style={{ borderColor: 'var(--border)' }}>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>{fam.name}</span>
                  <Badge>{fam.task_type}</Badge>
                  <Badge mono>target: {fam.target_column}</Badge>
                </div>
                <Button size="sm" variant="ghost" aria-label={`Delete ${fam.name}`} onClick={() => void removeFamily(fam.model_id)}>
                  <Trash2 size={14} />
                </Button>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-[12.5px] tabular-nums">
                  <thead>
                    <tr style={{ backgroundColor: 'var(--surface-subtle)' }}>
                      <th className="px-4 py-2 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Version</th>
                      <th className="px-3 py-2 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Algorithm</th>
                      <th className="px-3 py-2 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Stage</th>
                      <th className="px-3 py-2 border-b font-medium text-right" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>CV</th>
                      <th className="px-3 py-2 border-b font-medium text-right" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Holdout</th>
                      <th className="px-3 py-2 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Created</th>
                      <th className="px-4 py-2 border-b font-medium text-right" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {fam.versions.map((v) => (
                      <tr key={v.version} className="border-b last:border-b-0" style={{ borderColor: 'var(--border)' }}>
                        <td className="px-4 py-2.5 font-mono-code font-medium">
                          <button
                            onClick={() => onOpenExperiment(v.experiment_id)}
                            className="hover:underline cursor-pointer"
                            style={{ color: 'var(--accent-strong)' }}
                          >
                            v{v.version}
                          </button>
                        </td>
                        <td className="px-3 py-2.5" style={{ color: 'var(--text)' }}>{v.algorithm ?? '—'}</td>
                        <td className="px-3 py-2.5"><Badge tone={STAGE_TONE[v.stage]}>{v.stage}</Badge></td>
                        <td className="px-3 py-2.5 text-right">{v.primary_metric}: {formatMetric(v.cv_score)}</td>
                        <td className="px-3 py-2.5 text-right">{formatMetric(v.holdout_score)}</td>
                        <td className="px-3 py-2.5" style={{ color: 'var(--text-muted)' }}>{formatRelativeDate(v.created_at)}</td>
                        <td className="px-4 py-2.5 text-right">
                          <div className="inline-flex items-center justify-end gap-2">
                            {v.pipeline_artifact_id && (
                              <a
                                href={api.downloadUrl(v.pipeline_artifact_id)}
                                className="inline-flex items-center gap-1 rounded border px-2 py-1 text-[11.5px] font-medium hover:opacity-80"
                                style={{ borderColor: 'var(--border)', color: 'var(--accent-strong)', backgroundColor: 'var(--surface-subtle)' }}
                                title="Download fitted .joblib pipeline"
                              >
                                <Download size={12} /> .joblib
                              </a>
                            )}
                            <select
                              value={v.stage}
                              onChange={(e) => void changeStage(fam.model_id, v.version, e.target.value as ModelStage)}
                              className="rounded border px-2 py-1 text-[12px]"
                              style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)', color: 'var(--text)' }}
                              aria-label={`Stage for ${fam.name} v${v.version}`}
                            >
                              <option value="candidate">candidate</option>
                              <option value="staging">staging</option>
                              <option value="production">production</option>
                              <option value="archived">archived</option>
                            </select>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          ))}
        </div>
      )}
    </div>
  )
}
