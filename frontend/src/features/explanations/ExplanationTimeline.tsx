import React, { useMemo, useState } from 'react'
import { ChevronDown, ChevronRight } from 'lucide-react'
import { Badge, Panel, SectionHeader } from '../../components/ui'
import type { EventStatus, OperationEvent } from '../../types/api'

interface ExplanationTimelineProps {
  events: OperationEvent[]
  title?: string
}

const STATUS_TONE: Record<EventStatus, 'success' | 'warning' | 'neutral' | 'error'> = {
  applied: 'success',
  proposed: 'warning',
  skipped: 'neutral',
  failed: 'error',
}

function categoryForOp(op: string): string {
  if (op.includes('duplicate') || op.includes('missing_target')) return 'Data cleaning'
  if (op.includes('imputation') || op.includes('scaling') || op.includes('encoding') || op.includes('outlier'))
    return 'Feature engineering'
  if (op.includes('split') || op.includes('model_cv')) return 'Model training'
  if (op.includes('selection')) return 'Final model selection'
  if (op.includes('evaluation') || op.includes('export')) return 'Model evaluation'
  return 'System'
}

export const ExplanationTimeline: React.FC<ExplanationTimelineProps> = ({
  events,
  title = 'AI explanation workspace',
}) => {
  const [filter, setFilter] = useState<'all' | EventStatus>('all')
  const [expanded, setExpanded] = useState<Record<string, boolean>>({})

  const filtered = useMemo(
    () => (filter === 'all' ? events : events.filter((e) => e.status === filter)),
    [events, filter],
  )

  return (
    <div className="space-y-3">
      <SectionHeader
        title={title}
        subtitle="Chronological explanations generated strictly from recorded execution logs — never fabricated operations."
        action={
          <div className="flex flex-wrap gap-1.5">
            {(['all', 'applied', 'skipped', 'failed'] as const).map((status) => (
              <button
                key={status}
                onClick={() => setFilter(status)}
                className="px-2.5 py-1 rounded-lg border text-[12px] font-medium cursor-pointer"
                style={{
                  backgroundColor: filter === status ? 'var(--accent-soft)' : 'var(--surface)',
                  borderColor: filter === status ? 'var(--accent-border)' : 'var(--border)',
                  color: filter === status ? 'var(--accent)' : 'var(--text-secondary)',
                }}
              >
                {status === 'all' ? `All (${events.length})` : `${status} (${events.filter((e) => e.status === status).length})`}
              </button>
            ))}
          </div>
        }
      />

      {filtered.length === 0 ? (
        <Panel className="p-6 text-center text-[13px]">
          <span style={{ color: 'var(--text-muted)' }}>No events match the selected filter.</span>
        </Panel>
      ) : (
        <div className="space-y-2.5">
          {filtered.map((ev) => {
            const isOpen = !!expanded[ev.event_id]
            const category = categoryForOp(ev.operation_key)
            return (
              <Panel key={ev.event_id} className="overflow-hidden">
                <div className="px-4 py-3.5">
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2 min-w-0">
                      <span
                        className="font-mono-code text-[11px] px-1.5 py-0.5 rounded"
                        style={{ backgroundColor: 'var(--surface-subtle)', color: 'var(--text-muted)' }}
                      >
                        #{ev.sequence}
                      </span>
                      <h4 className="text-[14px] font-semibold" style={{ color: 'var(--text)' }}>
                        {ev.title}
                      </h4>
                      <Badge tone={STATUS_TONE[ev.status]}>{ev.status}</Badge>
                      <Badge>{category}</Badge>
                    </div>
                    <div className="flex items-center gap-3 text-[12px] tabular-nums" style={{ color: 'var(--text-muted)' }}>
                      {ev.duration_ms > 0 && <span>{ev.duration_ms.toFixed(0)} ms</span>}
                      <button
                        onClick={() => setExpanded((prev) => ({ ...prev, [ev.event_id]: !prev[ev.event_id] }))}
                        className="inline-flex items-center gap-1 cursor-pointer hover:underline font-medium"
                        style={{ color: 'var(--accent)' }}
                      >
                        {isOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                        Technical details
                      </button>
                    </div>
                  </div>

                  <p className="text-[13px] mt-1.5 leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                    {ev.rendered_explanation}
                  </p>

                  {ev.columns.length > 0 && (
                    <div className="mt-2 flex flex-wrap items-center gap-1.5">
                      <span className="text-[11.5px]" style={{ color: 'var(--text-muted)' }}>
                        Columns affected:
                      </span>
                      {ev.columns.map((c) => (
                        <Badge key={c} mono>
                          {c}
                        </Badge>
                      ))}
                    </div>
                  )}

                  {isOpen && (
                    <div
                      className="mt-3 rounded-lg border p-3 font-mono-code text-[11.5px] overflow-x-auto"
                      style={{
                        backgroundColor: 'var(--surface-subtle)',
                        borderColor: 'var(--border)',
                        color: 'var(--text-secondary)',
                      }}
                    >
                      <pre className="m-0">
                        {JSON.stringify(
                          {
                            operation_key: ev.operation_key,
                            why: ev.reason,
                            input_summary: ev.input_summary,
                            parameters: ev.parameters,
                            output_summary: ev.output_summary,
                            warnings: ev.warnings,
                          },
                          null,
                          2,
                        )}
                      </pre>
                    </div>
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
