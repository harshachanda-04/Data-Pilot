import React, { useRef, useState } from 'react'
import { FileSpreadsheet, ShieldCheck, Upload } from 'lucide-react'
import { AlertBox, Button, Panel } from '../../components/ui'
import { api, ApiError } from '../../lib/api'
import type { DatasetProfile, HealthResponse } from '../../types/api'

interface UploadPanelProps {
  limits: HealthResponse['limits'] | null
  onUploaded: (profile: DatasetProfile) => void
  onMultiUploaded?: (profiles: DatasetProfile[]) => void
  compact?: boolean
}

export const UploadPanel: React.FC<UploadPanelProps> = ({
  limits,
  onUploaded,
  onMultiUploaded,
  compact = false,
}) => {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [statusLabel, setStatusLabel] = useState('')
  const [progress, setProgress] = useState(0)
  const [sampleLoading, setSampleLoading] = useState<'classification' | 'regression' | null>(null)
  const [error, setError] = useState<{ message: string; hint?: string } | null>(null)

  const maxMb = limits?.max_upload_mb ?? 25
  const maxRows = limits?.max_rows ?? 50000
  const maxCols = limits?.max_cols ?? 200

  async function handleFiles(fileList: FileList | null | undefined) {
    if (!fileList || fileList.length === 0) return
    const files = Array.from(fileList)
    setError(null)
    for (const file of files) {
      const lower = file.name.toLowerCase()
      if (!lower.endsWith('.csv') && !lower.endsWith('.xlsx')) {
        setError({
          message: `Unsupported file type for "${file.name}".`,
          hint: 'Upload .csv or .xlsx tabular files only.',
        })
        return
      }
      if (file.size > maxMb * 1024 * 1024) {
        setError({
          message: `"${file.name}" exceeds the ${maxMb} MB limit.`,
          hint: 'Reduce row count or remove unused columns before uploading.',
        })
        return
      }
    }

    setUploading(true)
    setProgress(0)
    const uploaded: DatasetProfile[] = []
    try {
      for (let i = 0; i < files.length; i++) {
        const f = files[i]
        setStatusLabel(
          files.length > 1 ? `Uploading ${i + 1} of ${files.length}: ${f.name}` : `Uploading ${f.name}`,
        )
        const profile = await api.uploadDataset(f, (pct) => setProgress(pct))
        uploaded.push(profile)
      }
      if (uploaded.length === 1) {
        onUploaded(uploaded[0])
      } else if (uploaded.length > 1) {
        if (onMultiUploaded) onMultiUploaded(uploaded)
        else onUploaded(uploaded[uploaded.length - 1])
      }
    } catch (err) {
      if (err instanceof ApiError) {
        setError({ message: err.message, hint: err.hint })
      } else {
        setError({ message: 'Upload failed. Check that the backend API is running.' })
      }
    } finally {
      setUploading(false)
      setProgress(0)
      setStatusLabel('')
      if (inputRef.current) inputRef.current.value = ''
    }
  }

  async function handleSample(kind: 'classification' | 'regression') {
    setError(null)
    setSampleLoading(kind)
    try {
      const profile = await api.loadSample(kind)
      onUploaded(profile)
    } catch (err) {
      setError({
        message: err instanceof ApiError ? err.message : 'Could not load sample dataset.',
      })
    } finally {
      setSampleLoading(null)
    }
  }

  return (
    <Panel className={compact ? 'p-4' : 'p-6'}>
      <div
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragging(false)
          void handleFiles(e.dataTransfer.files)
        }}
        onClick={() => !uploading && inputRef.current?.click()}
        onKeyDown={(e) => {
          if ((e.key === 'Enter' || e.key === ' ') && !uploading) {
            e.preventDefault()
            inputRef.current?.click()
          }
        }}
        role="button"
        tabIndex={0}
        aria-label="Upload one or more CSV or XLSX datasets"
        className={`rounded-md border-2 border-dashed transition-colors duration-150 cursor-pointer text-center ${
          compact ? 'px-4 py-6' : 'px-6 py-10'
        }`}
        style={{
          borderColor: dragging ? 'var(--accent)' : 'var(--border-strong)',
          backgroundColor: dragging ? 'var(--accent-soft)' : 'var(--surface-subtle)',
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".csv,.xlsx"
          multiple
          className="hidden"
          onChange={(e) => void handleFiles(e.target.files)}
        />
        <div
          className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-md border"
          style={{
            backgroundColor: 'var(--surface)',
            borderColor: dragging ? 'var(--accent-border)' : 'var(--border)',
            color: 'var(--text-secondary)',
          }}
        >
          <Upload size={18} />
        </div>
        <div className="text-[14px] font-semibold" style={{ color: 'var(--text)' }}>
          {uploading
            ? progress < 100
              ? `${statusLabel} (${progress}%)`
              : 'Validating & profiling schema…'
            : 'Drop one or more CSV / XLSX datasets'}
        </div>
        <p className="text-[12px] mt-1 tabular-nums" style={{ color: 'var(--text-secondary)' }}>
          Multi-file upload supported · Max {maxMb} MB per file · Up to {maxRows.toLocaleString()} rows × {maxCols} cols
        </p>

        {!uploading && (
          <div className="mt-3.5">
            <Button
              size="sm"
              variant="primary"
              onClick={(e) => {
                e.stopPropagation()
                inputRef.current?.click()
              }}
            >
              Browse files
            </Button>
          </div>
        )}

        {uploading && (
          <div
            className="mt-4 mx-auto max-w-xs h-1.5 rounded-full overflow-hidden"
            style={{ backgroundColor: 'var(--border)' }}
          >
            {progress < 100 ? (
              <div
                className="h-full transition-all duration-150"
                style={{ width: `${progress}%`, backgroundColor: 'var(--accent)' }}
              />
            ) : (
              <div
                className="h-full w-1/3 animate-indeterminate"
                style={{ backgroundColor: 'var(--accent)' }}
              />
            )}
          </div>
        )}
      </div>

      <div className="mt-3.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-[12px]" style={{ color: 'var(--text-secondary)' }}>
          <ShieldCheck size={14} style={{ color: 'var(--success)' }} />
          <span>Raw uploads stay immutable. Files are never silently merged or trained automatically.</span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button
            size="sm"
            variant="secondary"
            disabled={uploading || sampleLoading !== null}
            onClick={(e) => {
              e.stopPropagation()
              void handleSample('classification')
            }}
          >
            <FileSpreadsheet size={13} />
            {sampleLoading === 'classification' ? 'Loading…' : 'Classification sample'}
          </Button>
          <Button
            size="sm"
            variant="secondary"
            disabled={uploading || sampleLoading !== null}
            onClick={(e) => {
              e.stopPropagation()
              void handleSample('regression')
            }}
          >
            <FileSpreadsheet size={13} />
            {sampleLoading === 'regression' ? 'Loading…' : 'Regression sample'}
          </Button>
        </div>
      </div>

      {error && (
        <AlertBox tone="error" title={error.message} className="mt-3.5">
          {error.hint || 'Verify the file format and try uploading again.'}
        </AlertBox>
      )}
    </Panel>
  )
}
