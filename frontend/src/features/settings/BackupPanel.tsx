import React, { useEffect, useState } from 'react'
import { Download, HardDrive, Upload } from 'lucide-react'
import { AlertBox, Badge, Button, Panel } from '../../components/ui'
import { api } from '../../lib/api'
import type { BackupStatusResponse } from '../../types/api'

interface BackupPanelProps {
  onRestored: () => void
}

export const BackupPanel: React.FC<BackupPanelProps> = ({ onRestored }) => {
  const [status, setStatus] = useState<BackupStatusResponse | null>(null)
  const [overwrite, setOverwrite] = useState(true)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<{ tone: 'success' | 'error'; text: string } | null>(null)

  async function loadStatus() {
    try {
      setStatus(await api.getBackupStatus())
    } catch {
      setStatus(null)
    }
  }

  useEffect(() => {
    void loadStatus()
  }, [])

  async function handleRestore(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    setBusy(true)
    setMsg(null)
    try {
      const res = await api.importBackup(file, overwrite)
      setMsg({
        tone: 'success',
        text: `Restored ${res.restored_files} file(s) (${res.skipped_files} skipped). Workspace now has ${res.workspace_counts.datasets} dataset(s), ${res.workspace_counts.experiments} experiment(s), and ${res.workspace_counts.registry_models} registered model(s).`,
      })
      void loadStatus()
      onRestored()
    } catch (err) {
      setMsg({ tone: 'error', text: err instanceof Error ? err.message : 'Restore failed.' })
    } finally {
      setBusy(false)
    }
  }

  return (
    <Panel className="p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <HardDrive size={16} style={{ color: 'var(--accent)' }} />
          <h3 className="text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>
            Storage, backup & restore
          </h3>
        </div>
        {status && (
          <Badge tone={status.persistent ? 'success' : 'warning'}>
            {status.persistent ? 'Local persistent storage' : 'Temporary server storage'}
          </Badge>
        )}
      </div>

      {status && (
        <AlertBox tone={status.persistent ? 'info' : 'warning'}>
          {status.note}
        </AlertBox>
      )}

      {status && (
        <dl className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-[13px] tabular-nums">
          {[
            ['Datasets', status.counts.datasets],
            ['Experiments', status.counts.experiments],
            ['Registry models', status.counts.registry_models],
            ['Prediction logs', status.counts.prediction_history],
          ].map(([k, v]) => (
            <div key={String(k)} className="rounded-lg border p-3" style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)' }}>
              <dt className="text-[11.5px]" style={{ color: 'var(--text-muted)' }}>{k}</dt>
              <dd className="font-mono-code font-semibold text-[16px]" style={{ color: 'var(--text)' }}>{v}</dd>
            </div>
          ))}
        </dl>
      )}

      <div className="flex flex-wrap items-center gap-3 pt-1">
        <a href={api.backupExportUrl()} className="inline-flex">
          <Button variant="primary" size="sm">
            <Download size={14} /> Download workspace backup (.zip)
          </Button>
        </a>

        <label className="inline-flex">
          <input
            type="file"
            accept=".zip,application/zip"
            className="hidden"
            disabled={busy}
            onChange={(e) => void handleRestore(e)}
          />
          <span
            className="inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-[12.5px] font-medium cursor-pointer"
            style={{
              backgroundColor: 'var(--surface-subtle)',
              borderColor: 'var(--border)',
              color: 'var(--text)',
              opacity: busy ? 0.6 : 1,
            }}
          >
            <Upload size={14} /> {busy ? 'Restoring…' : 'Restore backup (.zip)'}
          </span>
        </label>

        <label className="inline-flex items-center gap-1.5 text-[12px] cursor-pointer" style={{ color: 'var(--text-secondary)' }}>
          <input type="checkbox" checked={overwrite} onChange={(e) => setOverwrite(e.target.checked)} />
          Overwrite matching IDs
        </label>
      </div>

      {msg && <AlertBox tone={msg.tone}>{msg.text}</AlertBox>}

      <div className="rounded-md p-3 text-[12px] space-y-1" style={{ backgroundColor: 'var(--surface-subtle)', color: 'var(--text-secondary)' }}>
        <div className="font-semibold" style={{ color: 'var(--text)' }}>Local persistent storage mode (your computer)</div>
        <p>
          When running DataPilot locally, set <code className="font-mono-code">DATAPILOT_STORAGE_MODE=local</code> (the default) and optionally{' '}
          <code className="font-mono-code">DATAPILOT_DATA_DIR=./data</code> so all datasets, models, and history persist across restarts without backups.
        </p>
      </div>
    </Panel>
  )
}
