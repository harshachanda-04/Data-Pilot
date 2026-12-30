import React, { useEffect, useMemo, useState } from 'react'
import { Cpu, Search } from 'lucide-react'
import { Badge, Panel, SectionHeader } from '../../components/ui'
import { api } from '../../lib/api'
import type { ModelCatalogItem, TaskType } from '../../types/api'

export const ModelLibraryView: React.FC = () => {
  const [models, setModels] = useState<ModelCatalogItem[]>([])
  const [filter, setFilter] = useState<'all' | TaskType>('all')
  const [familyFilter, setFamilyFilter] = useState('all')
  const [query, setQuery] = useState('')

  useEffect(() => {
    void api.listModels(undefined, false).then(setModels)
  }, [])

  const families = useMemo(
    () => ['all', ...Array.from(new Set(models.map((m) => m.family).filter((f): f is string => Boolean(f))))],
    [models],
  )
  const installedCount = useMemo(() => models.filter((m) => m.available !== false).length, [models])

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase()
    return models.filter((m) => {
      if (filter !== 'all' && m.task_type !== filter) return false
      if (familyFilter !== 'all' && m.family !== familyFilter) return false
      if (!q) return true
      return (
        m.display_name.toLowerCase().includes(q) ||
        m.description.toLowerCase().includes(q) ||
        m.key.toLowerCase().includes(q) ||
        (m.family ?? '').toLowerCase().includes(q)
      )
    })
  }, [models, filter, familyFilter, query])

  return (
    <div className="space-y-5">
      <SectionHeader
        title={`Model library (${installedCount} installed)`}
        subtitle="Inspect every supervised baseline, linear, tree, boosting, kernel, and neural estimator available in this runtime."
        action={
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={familyFilter}
              onChange={(e) => setFamilyFilter(e.target.value)}
              aria-label="Filter by algorithm family"
              className="px-2.5 py-1.5 rounded-lg border text-[12.5px]"
              style={{
                backgroundColor: 'var(--surface)',
                borderColor: 'var(--border)',
                color: 'var(--text)',
              }}
            >
              {families.map((f) => (
                <option key={f} value={f}>
                  {f === 'all' ? 'All families' : f}
                </option>
              ))}
            </select>
            <div className="relative">
              <Search size={14} className="absolute left-2.5 top-1/2 -translate-y-1/2" style={{ color: 'var(--text-muted)' }} />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search algorithms…"
                className="pl-8 pr-3 py-1.5 rounded-lg border text-[12.5px]"
                style={{
                  backgroundColor: 'var(--surface)',
                  borderColor: 'var(--border)',
                  color: 'var(--text)',
                }}
              />
            </div>
            <div
              className="inline-flex rounded-lg border p-0.5 text-[12px]"
              style={{ borderColor: 'var(--border)', backgroundColor: 'var(--surface-subtle)' }}
            >
              {(['all', 'classification', 'regression'] as const).map((t) => (
                <button
                  key={t}
                  onClick={() => setFilter(t)}
                  className="px-2.5 py-1 rounded-md font-medium capitalize cursor-pointer"
                  style={{
                    backgroundColor: filter === t ? 'var(--surface)' : 'transparent',
                    color: filter === t ? 'var(--text)' : 'var(--text-muted)',
                  }}
                >
                  {t}
                </button>
              ))}
            </div>
          </div>
        }
      />

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
        {visible.map((m) => {
          const installed = m.available !== false
          return (
            <Panel key={m.key} interactive className="p-4 flex flex-col gap-2.5">
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2.5 min-w-0">
                  <span
                    className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border"
                    style={{
                      backgroundColor: installed ? 'var(--accent-soft)' : 'var(--warning-soft)',
                      borderColor: installed ? 'var(--accent-border)' : 'transparent',
                      color: installed ? 'var(--accent)' : 'var(--warning)',
                    }}
                  >
                    <Cpu size={15} />
                  </span>
                  <div className="min-w-0">
                    <div className="text-[14px] font-semibold truncate" style={{ color: 'var(--text)' }}>
                      {m.display_name}
                    </div>
                    <div className="font-mono-code text-[11px]" style={{ color: 'var(--text-muted)' }}>
                      {m.key}
                    </div>
                  </div>
                </div>
                <Badge tone={installed ? 'success' : 'warning'}>
                  {installed ? 'installed' : 'optional'}
                </Badge>
              </div>

              <p className="text-[12.5px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                {m.description}
              </p>

              <div className="mt-auto pt-2 flex flex-wrap items-center gap-1.5">
                <Badge>{m.task_type}</Badge>
                {m.family && <Badge tone="neutral">{m.family}</Badge>}
                {m.speed && (
                  <Badge tone={m.speed === 'fast' ? 'success' : m.speed === 'medium' ? 'neutral' : 'warning'}>
                    {m.speed}
                  </Badge>
                )}
                {!installed && m.requires_package && (
                  <Badge tone="warning" mono>
                    pip install {m.requires_package}
                  </Badge>
                )}
              </div>
            </Panel>
          )
        })}
      </div>
    </div>
  )
}
