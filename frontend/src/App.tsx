import React, { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Activity,
  Bell,
  BookOpen,
  Boxes,
  Cpu,
  Database,
  Download,
  FileBarChart,
  FlaskConical,
  GitCompare,
  GitMerge,
  HelpCircle,
  LayoutDashboard,
  Menu,
  Moon,
  NotebookText,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Settings as SettingsIcon,
  ShieldCheck,
  Sliders,
  Sparkles,
  Sun,
  Trash2,
  Upload,
  X,
} from 'lucide-react'
import { PlotlyChart } from './components/PlotlyChart'
import { AlertBox, Badge, Button, EmptyState, Panel, SectionHeader } from './components/ui'
import { AutoEdaView } from './features/datasets/AutoEdaView'
import { CleaningAssistantView } from './features/datasets/CleaningAssistantView'
import { DatasetCombineView } from './features/datasets/DatasetCombineView'
import { DatasetProfileView } from './features/datasets/DatasetProfileView'
import { BackupPanel } from './features/settings/BackupPanel'
import { BatchPredictPanel } from './features/experiments/BatchPredictPanel'
import { ExperimentResultsView } from './features/experiments/ExperimentResultsView'
import { ExperimentSetupView } from './features/experiments/ExperimentSetupView'
import { NotebookView } from './features/experiments/NotebookView'
import { PredictPanel } from './features/experiments/PredictPanel'
import { ExportsView } from './features/exports/ExportsView'
import { ModelLibraryView } from './features/models/ModelLibraryView'
import { ModelRegistryView } from './features/models/ModelRegistryView'
import { PreparationView } from './features/preparation/PreparationView'
import { ReportsView } from './features/reports/ReportsView'
import { UploadPanel } from './features/upload/UploadPanel'
import { API_BASE, api, DEFAULT_PREPROCESSING, formatBytes, formatMetric, formatRelativeDate } from './lib/api'
import type {
  DatasetListItem,
  DatasetProfile,
  ExperimentResponse,
  HealthResponse,
  OperationEvent,
  PreprocessingOptions,
} from './types/api'

type NavSection =
  | 'overview'
  | 'upload'
  | 'datasets'
  | 'combine'
  | 'experiments'
  | 'predict'
  | 'models'
  | 'registry'
  | 'notebooks'
  | 'reports'
  | 'docs'
  | 'settings'

type DatasetTab =
  | 'overview'
  | 'preview'
  | 'quality'
  | 'statistics'
  | 'correlations'
  | 'eda'
  | 'cleaning'
  | 'preparation'
  | 'experiments'
  | 'exports'

interface ToastItem {
  id: number
  tone: 'success' | 'error' | 'info'
  text: string
}

export default function App() {
  const [dark, setDark] = useState(true)
  const [collapsed, setCollapsed] = useState(false)
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)
  const [nav, setNav] = useState<NavSection>('overview')
  const [datasetTab, setDatasetTab] = useState<DatasetTab>('overview')

  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [backendOffline, setBackendOffline] = useState(false)
  const [backendError, setBackendError] = useState('')
  const [datasets, setDatasets] = useState<DatasetListItem[]>([])
  const [experiments, setExperiments] = useState<ExperimentResponse[]>([])

  const [activeDataset, setActiveDataset] = useState<DatasetProfile | null>(null)
  const [activeExperiment, setActiveExperiment] = useState<ExperimentResponse | null>(null)
  const [activeEvents, setActiveEvents] = useState<OperationEvent[]>([])
  const [compareIds, setCompareIds] = useState<string[]>([])
  const [predictExpId, setPredictExpId] = useState('')
  const [studioMode, setStudioMode] = useState<'manual' | 'batch'>('manual')

  const [globalSearch, setGlobalSearch] = useState('')
  const [notifOpen, setNotifOpen] = useState(false)
  const [toasts, setToasts] = useState<ToastItem[]>([])

  // Per-dataset draft state (target is never silently guessed)
  const [targetColumn, setTargetColumn] = useState('')
  const [excludedFeatures, setExcludedFeatures] = useState<string[]>([])
  const [prepOptions, setPrepOptions] = useState<PreprocessingOptions>({ ...DEFAULT_PREPROCESSING })

  const pushToast = useCallback((tone: ToastItem['tone'], text: string) => {
    const id = Date.now() + Math.floor(Math.random() * 1000)
    setToasts((prev) => [...prev.slice(-3), { id, tone, text }])
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id))
    }, 3400)
  }, [])

  useEffect(() => {
    document.documentElement.dataset.theme = dark ? 'dark' : 'light'
  }, [dark])

  const refreshLists = useCallback(async () => {
    try {
      const [h, ds, exps] = await Promise.all([
        api.health(),
        api.listDatasets(),
        api.listExperiments(),
      ])
      setHealth(h)
      setDatasets(ds)
      setExperiments(exps)
      setBackendOffline(false)
      setBackendError('')
    } catch (err) {
      setBackendOffline(true)
      setBackendError(err instanceof Error ? `${err.name}: ${err.message}` : String(err))
    }
  }, [])

  useEffect(() => {
    void refreshLists()
  }, [refreshLists])

  // Poll live status while an experiment is active
  useEffect(() => {
    if (!activeExperiment) return
    if (['COMPLETED', 'FAILED', 'CANCELLED'].includes(activeExperiment.status)) return
    const timer = setInterval(async () => {
      try {
        const [exp, evs] = await Promise.all([
          api.getExperiment(activeExperiment.experiment_id),
          api.getExperimentEvents(activeExperiment.experiment_id),
        ])
        setActiveExperiment(exp)
        setActiveEvents(evs)
        if (['COMPLETED', 'FAILED', 'CANCELLED'].includes(exp.status)) {
          void refreshLists()
          pushToast(
            exp.status === 'COMPLETED' ? 'success' : 'error',
            exp.status === 'COMPLETED'
              ? `Experiment ${exp.experiment_id} completed.`
              : `Experiment ${exp.experiment_id} ended (${exp.status}).`,
          )
        }
      } catch {
        // transient poll error ignored
      }
    }, 650)
    return () => clearInterval(timer)
  }, [activeExperiment?.experiment_id, activeExperiment?.status, refreshLists, pushToast])

  async function openDataset(id: string, tab: DatasetTab = 'overview') {
    const profile = await api.getDataset(id)
    setActiveDataset(profile)
    setTargetColumn('')
    setExcludedFeatures([])
    setPrepOptions({ ...DEFAULT_PREPROCESSING })
    setDatasetTab(tab)
    setNav('datasets')
    setGlobalSearch('')
    setMobileMenuOpen(false)
  }

  function handleUploaded(profile: DatasetProfile) {
    setActiveDataset(profile)
    setTargetColumn('')
    setExcludedFeatures([])
    setPrepOptions({ ...DEFAULT_PREPROCESSING })
    setDatasetTab('overview')
    setNav('datasets')
    void refreshLists()
    pushToast('success', `Uploaded ${profile.filename} (${profile.row_count.toLocaleString()} rows).`)
  }

  async function exploreSampleProject() {
    try {
      const profile = await api.loadSample('classification')
      handleUploaded(profile)
    } catch {
      pushToast('error', 'Failed to load sample dataset.')
    }
  }

  async function openExperiment(expId: string) {
    const [exp, evs] = await Promise.all([
      api.getExperiment(expId),
      api.getExperimentEvents(expId),
    ])
    setActiveExperiment(exp)
    setActiveEvents(evs)
    setNav('experiments')
    setGlobalSearch('')
    setMobileMenuOpen(false)
  }

  function handleExperimentStarted(exp: ExperimentResponse) {
    setActiveExperiment(exp)
    setActiveEvents([])
    setNav('experiments')
    void refreshLists()
    pushToast('info', `Started training experiment ${exp.experiment_id}.`)
  }

  async function handleDeleteDataset(id: string) {
    await api.deleteDataset(id)
    if (activeDataset?.dataset_id === id) setActiveDataset(null)
    void refreshLists()
    pushToast('info', 'Dataset and linked experiments removed.')
  }

  async function handleDeleteExperiment(id: string, e: React.MouseEvent) {
    e.stopPropagation()
    await api.deleteExperiment(id)
    setCompareIds((prev) => prev.filter((x) => x !== id))
    if (activeExperiment?.experiment_id === id) setActiveExperiment(null)
    void refreshLists()
    pushToast('info', `Deleted experiment ${id}.`)
  }

  function toggleCompare(id: string, e: React.MouseEvent) {
    e.stopPropagation()
    setCompareIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : prev.length < 4 ? [...prev, id] : prev,
    )
  }

  const comparedExperiments = experiments.filter(
    (e) => compareIds.includes(e.experiment_id) && e.status === 'COMPLETED',
  )
  const runningCount = experiments.filter(
    (e) => !['COMPLETED', 'FAILED', 'CANCELLED'].includes(e.status),
  ).length
  const latestDatasetExp = activeDataset
    ? experiments.find((e) => e.dataset_id === activeDataset.dataset_id) ?? null
    : null

  const searchResults = useMemo(() => {
    const q = globalSearch.trim().toLowerCase()
    if (!q) return { ds: [] as DatasetListItem[], exps: [] as ExperimentResponse[] }
    return {
      ds: datasets.filter((d) => d.filename.toLowerCase().includes(q)).slice(0, 4),
      exps: experiments
        .filter(
          (e) =>
            e.experiment_id.toLowerCase().includes(q) ||
            e.dataset_filename.toLowerCase().includes(q) ||
            e.config.target_column.toLowerCase().includes(q),
        )
        .slice(0, 4),
    }
  }, [globalSearch, datasets, experiments])

  const recentNotifications = useMemo(
    () =>
      experiments.slice(0, 5).map((e) => ({
        id: e.experiment_id,
        title:
          e.status === 'COMPLETED'
            ? `${e.dataset_filename} completed`
            : e.status === 'FAILED'
              ? `${e.dataset_filename} failed`
              : `${e.dataset_filename} · ${e.stage_label}`,
        sub: `${e.experiment_id} · ${formatRelativeDate(e.created_at)}`,
        tone: e.status === 'COMPLETED' ? 'success' : e.status === 'FAILED' ? 'error' : 'warning',
      })),
    [experiments],
  )

  const navItems: { id: NavSection; label: string; icon: React.ReactNode }[] = [
    { id: 'overview', label: 'Overview', icon: <LayoutDashboard size={17} /> },
    { id: 'datasets', label: 'Datasets', icon: <Database size={17} /> },
    { id: 'combine', label: 'Combine Datasets', icon: <GitMerge size={17} /> },
    { id: 'experiments', label: 'Experiments', icon: <FlaskConical size={17} /> },
    { id: 'predict', label: 'Live Prediction', icon: <Sparkles size={17} /> },
    { id: 'models', label: 'Model Library', icon: <Cpu size={17} /> },
    { id: 'registry', label: 'Model Registry', icon: <Boxes size={17} /> },
    { id: 'notebooks', label: 'Notebooks', icon: <NotebookText size={17} /> },
    { id: 'reports', label: 'Reports', icon: <FileBarChart size={17} /> },
    { id: 'docs', label: 'Documentation', icon: <BookOpen size={17} /> },
    { id: 'settings', label: 'Settings', icon: <SettingsIcon size={17} /> },
  ]

  const analysisTabs: { id: DatasetTab; label: string }[] = [
    { id: 'overview', label: 'Overview' },
    { id: 'preview', label: 'Data Preview' },
    { id: 'quality', label: 'Data Quality' },
    { id: 'statistics', label: 'Statistics' },
    { id: 'correlations', label: 'Correlations' },
    { id: 'eda', label: 'Auto EDA' },
    { id: 'cleaning', label: 'Cleaning Assistant' },
  ]

  const activityChart = useMemo(() => {
    const done = experiments.filter((e) => e.status === 'COMPLETED').slice(0, 8).reverse()
    if (!done.length) return null
    return {
      data: [
        {
          type: 'bar',
          x: done.map((e) => `${e.experiment_id.slice(0, 6)}`),
          y: done.map((e) => e.models.filter((m) => m.status === 'completed').length),
          marker: { color: dark ? '#3b82f6' : '#2563eb' },
          hovertemplate: 'Experiment %{x}<br>%{y} models completed<extra></extra>',
        },
      ],
      layout: {
        margin: { t: 18, r: 14, b: 36, l: 38 },
        yaxis: { title: 'Models', dtick: 1 },
      },
    }
  }, [experiments, dark])

  return (
    <div className="min-h-screen flex" style={{ backgroundColor: 'var(--bg)', color: 'var(--text)' }}>
      {/* Mobile drawer backdrop */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/50 lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
        />
      )}

      {/* Collapsible Left Sidebar */}
      <aside
        className={`fixed lg:sticky top-0 left-0 z-40 h-screen shrink-0 border-r flex flex-col transition-all duration-200 lg:translate-x-0 ${
          mobileMenuOpen ? 'translate-x-0' : '-translate-x-full'
        } ${collapsed ? 'lg:w-[68px] w-64' : 'w-64'}`}
        style={{ backgroundColor: 'var(--surface-secondary)', borderColor: 'var(--border)' }}
      >
        {/* Logo header */}
        <div className="h-14 px-3.5 flex items-center justify-between border-b" style={{ borderColor: 'var(--border)' }}>
          <button
            onClick={() => {
              setNav('overview')
              setMobileMenuOpen(false)
            }}
            className="flex items-center gap-2.5 text-left cursor-pointer min-w-0"
            title="DataPilot AI"
          >
            <svg
              width="24"
              height="24"
              viewBox="0 0 24 24"
              fill="none"
              className="shrink-0"
              aria-hidden="true"
            >
              <rect width="24" height="24" rx="5" fill={dark ? '#f4f4f5' : '#18181b'} />
              <path
                d="M7 16.5V7.5H11.6C14.1 7.5 15.8 9.2 15.8 12C15.8 14.8 14.1 16.5 11.6 16.5H7ZM9.3 14.5H11.5C12.8 14.5 13.5 13.5 13.5 12C13.5 10.5 12.8 9.5 11.5 9.5H9.3V14.5Z"
                fill={dark ? '#09090b' : '#fafafa'}
              />
              <rect x="16.5" y="14.5" width="2" height="2" fill="#3b82f6" />
            </svg>
            {!collapsed && (
              <span className="leading-none truncate flex items-baseline gap-1.5">
                <span className="text-[13.5px] font-semibold tracking-[-0.02em]" style={{ color: 'var(--text)' }}>
                  DataPilot
                </span>
                <span className="font-mono-code text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                  v0.1
                </span>
              </span>
            )}
          </button>
          <button
            className="hidden lg:inline-flex p-1 rounded cursor-pointer"
            style={{ color: 'var(--text-muted)' }}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            onClick={() => setCollapsed((c) => !c)}
          >
            {collapsed ? <PanelLeftOpen size={16} /> : <PanelLeftClose size={16} />}
          </button>
          <button
            className="lg:hidden p-1 cursor-pointer"
            aria-label="Close navigation"
            onClick={() => setMobileMenuOpen(false)}
          >
            <X size={18} />
          </button>
        </div>

        {/* Navigation links */}
        <nav className="p-2.5 space-y-0.5 flex-1 overflow-y-auto" aria-label="Primary navigation">
          {navItems.map((item) => {
            const active = nav === item.id || (nav === 'upload' && item.id === 'datasets')
            return (
              <button
                key={item.id}
                onClick={() => {
                  setNav(item.id)
                  setMobileMenuOpen(false)
                }}
                title={collapsed ? item.label : undefined}
                className={`w-full flex items-center gap-2.5 rounded-lg text-[13px] font-medium transition-colors cursor-pointer ${
                  collapsed ? 'lg:justify-center px-2.5 py-2.5' : 'px-3 py-2'
                }`}
                style={{
                  backgroundColor: active ? 'var(--surface-hover)' : 'transparent',
                  color: active ? 'var(--text)' : 'var(--text-secondary)',
                }}
              >
                <span className="shrink-0">{item.icon}</span>
                <span className={collapsed ? 'lg:hidden truncate' : 'truncate'}>{item.label}</span>
              </button>
            )
          })}
        </nav>

        {/* Sidebar bottom: API status, theme, docs */}
        <div className="p-2.5 border-t space-y-1" style={{ borderColor: 'var(--border)' }}>
          <div
            className={`flex items-center gap-2 rounded-md px-2.5 py-1.5 text-[11.5px] font-mono-code ${
              collapsed ? 'lg:justify-center' : ''
            }`}
            style={{ color: 'var(--text-muted)' }}
          >
            <Activity size={12} style={{ color: backendOffline ? 'var(--error)' : 'var(--success)' }} />
            <span className={collapsed ? 'lg:hidden' : ''}>
              {backendOffline
                ? 'api: offline'
                : API_BASE
                  ? `api: ${API_BASE.replace(/^https?:\/\//, '')}`
                  : import.meta.env.DEV
                    ? 'api: 127.0.0.1:8010'
                    : 'api: connected'}
            </span>
          </div>

          <button
            onClick={() => setDark((d) => !d)}
            title={dark ? 'Switch to light theme' : 'Switch to dark theme'}
            className={`w-full flex items-center gap-2 rounded-md px-2.5 py-1.5 text-[12px] cursor-pointer dp-row-hover ${
              collapsed ? 'lg:justify-center' : ''
            }`}
            style={{ color: 'var(--text-secondary)' }}
          >
            {dark ? <Sun size={14} /> : <Moon size={14} />}
            <span className={collapsed ? 'lg:hidden' : ''}>{dark ? 'Light theme' : 'Dark theme'}</span>
          </button>

          <button
            onClick={() => {
              setNav('docs')
              setMobileMenuOpen(false)
            }}
            title="Help & documentation"
            className={`w-full flex items-center gap-2 rounded-md px-2.5 py-1.5 text-[12px] cursor-pointer dp-row-hover ${
              collapsed ? 'lg:justify-center' : ''
            }`}
            style={{ color: 'var(--text-secondary)' }}
          >
            <HelpCircle size={14} />
            <span className={collapsed ? 'lg:hidden' : ''}>Documentation</span>
          </button>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Navigation Bar */}
        <header
          className="h-14 px-4 lg:px-6 border-b flex items-center justify-between gap-4 sticky top-0 z-20"
          style={{ backgroundColor: 'var(--surface-secondary)', borderColor: 'var(--border)' }}
        >
          <div className="flex items-center gap-3 min-w-0">
            <button
              className="lg:hidden p-1.5 rounded-lg border cursor-pointer"
              style={{ borderColor: 'var(--border)' }}
              aria-label="Open navigation"
              onClick={() => setMobileMenuOpen(true)}
            >
              <Menu size={17} />
            </button>
            <div className="text-[13px] font-medium truncate flex items-center gap-1.5" style={{ color: 'var(--text-secondary)' }}>
              <span style={{ color: 'var(--text-muted)' }}>DataPilot AI</span>
              <span style={{ color: 'var(--border-strong)' }}>/</span>
              <span style={{ color: 'var(--text)' }}>
                {nav === 'overview' && 'Overview'}
                {nav === 'upload' && 'Upload Dataset'}
                {nav === 'datasets' && (activeDataset ? activeDataset.filename : 'Datasets')}
                {nav === 'combine' && 'Combine Datasets'}
                {nav === 'experiments' &&
                  (activeExperiment ? activeExperiment.experiment_id : 'Experiments')}
                {nav === 'predict' && 'Live Prediction Studio'}
                {nav === 'models' && 'Model Library'}
                {nav === 'registry' && 'Model Registry'}
                {nav === 'notebooks' && 'Notebooks & Commands'}
                {nav === 'reports' && 'Reports'}
                {nav === 'docs' && 'Documentation'}
                {nav === 'settings' && 'Settings'}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {/* Global search */}
            <div className="relative hidden md:block">
              <Search size={14} className="absolute left-2.5 top-1/2 -translate-y-1/2" style={{ color: 'var(--text-muted)' }} />
              <input
                type="text"
                value={globalSearch}
                onChange={(e) => setGlobalSearch(e.target.value)}
                placeholder="Search datasets & runs…"
                aria-label="Global search"
                className="w-56 lg:w-64 pl-8 pr-3 py-1.5 rounded-lg border text-[12.5px]"
                style={{
                  backgroundColor: 'var(--surface)',
                  borderColor: 'var(--border)',
                  color: 'var(--text)',
                }}
              />
              {globalSearch.trim() && (
                <div
                  className="absolute right-0 mt-1.5 w-80 rounded-xl border p-2 z-50"
                  style={{
                    backgroundColor: 'var(--surface)',
                    borderColor: 'var(--border-strong)',
                    boxShadow: 'var(--shadow-md)',
                  }}
                >
                  {searchResults.ds.length === 0 && searchResults.exps.length === 0 ? (
                    <div className="px-3 py-2 text-[12px]" style={{ color: 'var(--text-muted)' }}>
                      No matching datasets or experiments.
                    </div>
                  ) : (
                    <div className="space-y-1 text-[12.5px]">
                      {searchResults.ds.map((d) => (
                        <button
                          key={d.dataset_id}
                          onClick={() => void openDataset(d.dataset_id)}
                          className="w-full text-left px-2.5 py-1.5 rounded-lg dp-row-hover flex items-center justify-between cursor-pointer"
                        >
                          <span className="font-mono-code truncate" style={{ color: 'var(--text)' }}>{d.filename}</span>
                          <Badge>dataset</Badge>
                        </button>
                      ))}
                      {searchResults.exps.map((e) => (
                        <button
                          key={e.experiment_id}
                          onClick={() => void openExperiment(e.experiment_id)}
                          className="w-full text-left px-2.5 py-1.5 rounded-lg dp-row-hover flex items-center justify-between cursor-pointer"
                        >
                          <span className="font-mono-code truncate" style={{ color: 'var(--accent)' }}>
                            {e.experiment_id} ({e.config.target_column})
                          </span>
                          <Badge tone="accent">run</Badge>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>

            {runningCount > 0 && (
              <Badge tone="accent">
                {runningCount} training
              </Badge>
            )}

            {/* Notifications popover */}
            <div className="relative">
              <button
                onClick={() => setNotifOpen((o) => !o)}
                aria-label="Notifications"
                className="p-2 rounded-lg border cursor-pointer relative dp-row-hover"
                style={{ borderColor: 'var(--border)', color: 'var(--text-secondary)' }}
              >
                <Bell size={15} />
                {recentNotifications.length > 0 && (
                  <span
                    className="h-1.5 w-1.5 rounded-full absolute top-1.5 right-1.5"
                    style={{ backgroundColor: 'var(--accent)' }}
                  />
                )}
              </button>
              {notifOpen && (
                <div
                  className="absolute right-0 mt-1.5 w-72 rounded-xl border p-2 z-50"
                  style={{
                    backgroundColor: 'var(--surface)',
                    borderColor: 'var(--border-strong)',
                    boxShadow: 'var(--shadow-md)',
                  }}
                >
                  <div className="px-2.5 py-1.5 text-[12px] font-semibold border-b mb-1" style={{ borderColor: 'var(--border)', color: 'var(--text)' }}>
                    Recent activity
                  </div>
                  {recentNotifications.length === 0 ? (
                    <div className="px-2.5 py-3 text-[12px]" style={{ color: 'var(--text-muted)' }}>
                      No recent experiment events yet.
                    </div>
                  ) : (
                    recentNotifications.map((n) => (
                      <button
                        key={n.id}
                        onClick={() => {
                          setNotifOpen(false)
                          void openExperiment(n.id)
                        }}
                        className="w-full text-left px-2.5 py-2 rounded-lg dp-row-hover cursor-pointer"
                      >
                        <div className="text-[12px] font-medium truncate" style={{ color: 'var(--text)' }}>{n.title}</div>
                        <div className="text-[11px] font-mono-code" style={{ color: 'var(--text-muted)' }}>{n.sub}</div>
                      </button>
                    ))
                  )}
                </div>
              )}
            </div>

            <button
              onClick={() => setNav('docs')}
              aria-label="Documentation shortcut"
              title="Documentation"
              className="p-2 rounded-md border cursor-pointer dp-row-hover hidden sm:inline-flex"
              style={{ borderColor: 'var(--border)', color: 'var(--text-secondary)' }}
            >
              <BookOpen size={14} />
            </button>
          </div>
        </header>

        <main
          key={`${nav}-${datasetTab}-${activeExperiment?.experiment_id ?? 'list'}-${activeDataset?.dataset_id ?? 'none'}`}
          className="animate-view-enter flex-1 p-4 lg:p-6 max-w-[1400px] w-full mx-auto space-y-5"
        >
          {backendOffline && (
            <AlertBox tone="error" title="Backend API unreachable">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <span>
                  {!import.meta.env.DEV ? (
                    <>
                      Could not reach the backend API{API_BASE ? <> (<code className="font-mono-code">{API_BASE}</code>)</> : null}. Free Render
                      instances sleep after idle and take ~30–60s to wake up — wait a moment and
                      retry (or hard-refresh with <code className="font-mono-code">Ctrl+Shift+R</code>).
                      {backendError && (
                        <>
                          {' '}
                          <span className="font-mono-code opacity-80">({backendError})</span>
                        </>
                      )}
                    </>
                  ) : (
                    <>
                      Start the FastAPI backend inside <code className="font-mono-code">backend/</code>{' '}
                      with <code className="font-mono-code">uvicorn app.main:app --port 8010 --reload</code>,
                      then refresh.
                    </>
                  )}
                </span>
                <Button size="sm" variant="secondary" onClick={() => void refreshLists()}>
                  Retry
                </Button>
              </div>
            </AlertBox>
          )}

          {health?.storage_mode === 'ephemeral' && nav !== 'settings' && (
            <AlertBox tone="warning" title="Temporary server storage">
              <div className="flex flex-wrap items-center justify-between gap-3 text-[12.5px]">
                <span>
                  Uploaded datasets, trained models, and history can be lost when the server restarts.
                  Download a ZIP backup or individual files to keep your work.
                </span>
                <Button size="sm" variant="secondary" onClick={() => setNav('settings')}>
                  Backup & restore
                </Button>
              </div>
            </AlertBox>
          )}

          {/* DASHBOARD / OVERVIEW */}
          {nav === 'overview' && (
            <div className="space-y-5">
              <div className="flex flex-wrap items-end justify-between gap-4 pb-4 border-b" style={{ borderColor: 'var(--border)' }}>
                <div>
                  <h1 className="text-[22px] font-semibold tracking-[-0.02em]" style={{ color: 'var(--text)' }}>
                    Your Data Science Workspace
                  </h1>
                  <p className="text-[13px] mt-0.5" style={{ color: 'var(--text-secondary)' }}>
                    Turn tabular datasets into reproducible, leakage-safe machine learning experiments.
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <Button variant="secondary" onClick={() => void exploreSampleProject()}>
                    Explore sample dataset
                  </Button>
                  <Button variant="primary" onClick={() => setNav('upload')}>
                    <Upload size={14} /> Upload dataset
                  </Button>
                </div>
              </div>

              {/* Compact inline metrics bar */}
              <Panel className="overflow-hidden">
                <div className="grid grid-cols-2 lg:grid-cols-4 divide-y lg:divide-y-0 lg:divide-x" style={{ borderColor: 'var(--border)' }}>
                  {[
                    ['Datasets', String(datasets.length), 'immutable raw storage'],
                    ['Experiments', String(experiments.length), `${runningCount} active`],
                    ['Formats', 'CSV · XLSX', `max ${health?.limits.max_upload_mb ?? 25} MB`],
                    ['Algorithms', '16 installed', '8 clf · 8 reg'],
                  ].map(([label, val, sub]) => (
                    <div key={label} className="px-4 py-3.5" style={{ borderColor: 'var(--border)' }}>
                      <div className="text-[11px] font-medium uppercase tracking-[0.04em]" style={{ color: 'var(--text-muted)' }}>
                        {label}
                      </div>
                      <div className="text-[19px] font-semibold tracking-[-0.02em] tabular-nums mt-0.5" style={{ color: 'var(--text)' }}>
                        {val}
                      </div>
                      <div className="text-[11.5px] font-mono-code mt-0.5" style={{ color: 'var(--text-muted)' }}>
                        {sub}
                      </div>
                    </div>
                  ))}
                </div>
              </Panel>

              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                <Panel className="lg:col-span-4 overflow-hidden">
                  <div className="px-4 py-3 border-b flex items-center justify-between" style={{ borderColor: 'var(--border)' }}>
                    <h2 className="text-[14px] font-semibold" style={{ color: 'var(--text)' }}>
                      Recent datasets
                    </h2>
                    <button
                      onClick={() => setNav('datasets')}
                      className="text-[12px] font-medium cursor-pointer"
                      style={{ color: 'var(--accent)' }}
                    >
                      View all
                    </button>
                  </div>
                  {datasets.length === 0 ? (
                    <div className="px-4 py-8 text-center text-[12.5px]" style={{ color: 'var(--text-muted)' }}>
                      No datasets uploaded yet. Upload a CSV/XLSX or explore the sample project.
                    </div>
                  ) : (
                    <div className="divide-y" style={{ borderColor: 'var(--border)' }}>
                      {datasets.slice(0, 5).map((ds) => (
                        <div
                          key={ds.dataset_id}
                          onClick={() => void openDataset(ds.dataset_id)}
                          className="dp-row-hover px-4 py-3 flex items-center justify-between gap-3 cursor-pointer"
                        >
                          <div className="min-w-0">
                            <div className="font-mono-code text-[12.5px] font-medium truncate" style={{ color: 'var(--text)' }}>
                              {ds.filename}
                            </div>
                            <div className="text-[11.5px] tabular-nums" style={{ color: 'var(--text-muted)' }}>
                              {ds.row_count.toLocaleString()} × {ds.column_count} · {formatBytes(ds.size_bytes)}
                            </div>
                          </div>
                          <Badge>{ds.extension}</Badge>
                        </div>
                      ))}
                    </div>
                  )}
                </Panel>

                <Panel className="lg:col-span-4 overflow-hidden">
                  <div className="px-4 py-3 border-b flex items-center justify-between" style={{ borderColor: 'var(--border)' }}>
                    <h2 className="text-[14px] font-semibold" style={{ color: 'var(--text)' }}>
                      Recent experiments
                    </h2>
                    <button
                      onClick={() => setNav('experiments')}
                      className="text-[12px] font-medium cursor-pointer"
                      style={{ color: 'var(--accent)' }}
                    >
                      View all
                    </button>
                  </div>
                  {experiments.length === 0 ? (
                    <div className="px-4 py-8 text-center text-[12.5px]" style={{ color: 'var(--text-muted)' }}>
                      No experiments run yet. Open a dataset and confirm a target column to begin.
                    </div>
                  ) : (
                    <div className="divide-y" style={{ borderColor: 'var(--border)' }}>
                      {experiments.slice(0, 5).map((exp) => {
                        const winner = exp.models.find((m) => m.selected)
                        return (
                          <div
                            key={exp.experiment_id}
                            onClick={() => void openExperiment(exp.experiment_id)}
                            className="dp-row-hover px-4 py-3 flex items-center justify-between gap-3 cursor-pointer"
                          >
                            <div className="min-w-0">
                              <div className="text-[12.5px] font-medium truncate" style={{ color: 'var(--text)' }}>
                                {exp.dataset_filename} → <span className="font-mono-code">{exp.config.target_column}</span>
                              </div>
                              <div className="text-[11.5px] tabular-nums truncate" style={{ color: 'var(--text-muted)' }}>
                                {winner
                                  ? `${winner.display_name} · ${exp.primary_metric}: ${formatMetric(winner.validation_metrics[exp.primary_metric]?.value)}`
                                  : exp.stage_label}
                              </div>
                            </div>
                            <Badge tone={exp.status === 'COMPLETED' ? 'success' : exp.status === 'FAILED' ? 'error' : 'warning'}>
                              {exp.status}
                            </Badge>
                          </div>
                        )
                      })}
                    </div>
                  )}
                </Panel>

                <Panel className="lg:col-span-4 p-4 flex flex-col">
                  <div className="text-[14px] font-semibold mb-1" style={{ color: 'var(--text)' }}>
                    Model training activity
                  </div>
                  <p className="text-[12px] mb-2" style={{ color: 'var(--text-muted)' }}>
                    Completed models per recent experiment.
                  </p>
                  {activityChart ? (
                    <PlotlyChart
                      data={activityChart.data}
                      layout={activityChart.layout}
                      height={190}
                      dark={dark}
                      ariaLabel="Recent experiment training activity"
                    />
                  ) : (
                    <div
                      className="flex-1 rounded-lg border border-dashed flex items-center justify-center p-6 text-center text-[12px]"
                      style={{ borderColor: 'var(--border-strong)', color: 'var(--text-muted)' }}
                    >
                      Run your first experiment to populate real training activity.
                    </div>
                  )}
                </Panel>
              </div>
            </div>
          )}

          {/* DEDICATED UPLOAD PAGE */}
          {nav === 'upload' && (
            <div className="space-y-5 max-w-4xl">
              <SectionHeader
                title="Upload Dataset"
                subtitle="Import a CSV or XLSX file to launch schema profiling, quality diagnostics, and AutoML setup."
              />
              <UploadPanel
                limits={health?.limits ?? null}
                onUploaded={handleUploaded}
                onMultiUploaded={(profs) => {
                  void refreshLists()
                  setNav('combine')
                  pushToast('success', `Uploaded ${profs.length} datasets — review relevance & combine.`)
                }}
              />
            </div>
          )}

          {/* DATASETS & ANALYSIS WORKSPACE */}
          {nav === 'datasets' && (
            <div className="space-y-5">
              {!activeDataset ? (
                <>
                  <SectionHeader
                    title="Datasets"
                    subtitle="Upload a new tabular file or open an existing dataset for analysis and preparation."
                    action={
                      <Button variant="primary" size="sm" onClick={() => setNav('upload')}>
                        <Upload size={14} /> Upload Dataset
                      </Button>
                    }
                  />
                  {datasets.length === 0 ? (
                    <EmptyState
                      icon={<Database size={20} />}
                      title="No datasets yet"
                      description="Upload a CSV or XLSX file or explore the synthetic sample project."
                      action={
                        <>
                          <Button variant="primary" onClick={() => setNav('upload')}>
                            Upload Dataset
                          </Button>
                          <Button variant="secondary" onClick={() => void exploreSampleProject()}>
                            Explore Sample Project
                          </Button>
                        </>
                      }
                    />
                  ) : (
                    <Panel className="overflow-hidden">
                      <table className="w-full text-left border-collapse text-[13px] tabular-nums">
                        <thead>
                          <tr style={{ backgroundColor: 'var(--surface-subtle)' }}>
                            <th className="px-4 py-2.5 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Filename</th>
                            <th className="px-3 py-2.5 border-b font-medium text-right" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Rows</th>
                            <th className="px-3 py-2.5 border-b font-medium text-right" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Cols</th>
                            <th className="px-3 py-2.5 border-b font-medium text-right" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Missing</th>
                            <th className="px-3 py-2.5 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Uploaded</th>
                            <th className="px-4 py-2.5 border-b font-medium text-right" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Actions</th>
                          </tr>
                        </thead>
                        <tbody>
                          {datasets.map((ds) => (
                            <tr key={ds.dataset_id} className="dp-row-hover border-b last:border-b-0" style={{ borderColor: 'var(--border)' }}>
                              <td className="px-4 py-2.5 font-mono-code font-medium">
                                <button
                                  onClick={() => void openDataset(ds.dataset_id)}
                                  className="hover:underline cursor-pointer"
                                  style={{ color: 'var(--accent)' }}
                                >
                                  {ds.filename}
                                </button>
                              </td>
                              <td className="px-3 py-2.5 text-right">{ds.row_count.toLocaleString()}</td>
                              <td className="px-3 py-2.5 text-right">{ds.column_count}</td>
                              <td className="px-3 py-2.5 text-right">{ds.missing_cells.toLocaleString()}</td>
                              <td className="px-3 py-2.5" style={{ color: 'var(--text-muted)' }}>{formatRelativeDate(ds.created_at)}</td>
                              <td className="px-4 py-2.5 text-right">
                                <div className="inline-flex gap-1.5">
                                  <Button size="sm" onClick={() => void openDataset(ds.dataset_id)}>
                                    Analyze
                                  </Button>
                                  <Button
                                    size="sm"
                                    variant="ghost"
                                    aria-label={`Delete ${ds.filename}`}
                                    onClick={() => void handleDeleteDataset(ds.dataset_id)}
                                  >
                                    <Trash2 size={14} />
                                  </Button>
                                </div>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </Panel>
                  )}
                </>
              ) : (
                <>
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <div className="flex items-center gap-2">
                        <h1 className="text-[22px] font-semibold font-mono-code tracking-tight" style={{ color: 'var(--text)' }}>
                          {activeDataset.filename}
                        </h1>
                        <Badge tone="accent">{activeDataset.extension}</Badge>
                      </div>
                      <p className="text-[12.5px] mt-0.5 tabular-nums" style={{ color: 'var(--text-muted)' }}>
                        ID: <span className="font-mono-code">{activeDataset.dataset_id}</span> ·{' '}
                        {activeDataset.row_count.toLocaleString()} rows × {activeDataset.column_count} cols ·{' '}
                        {formatBytes(activeDataset.memory_bytes || activeDataset.size_bytes)} memory
                      </p>
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      <a href={api.datasetDownloadUrl(activeDataset.dataset_id)} className="inline-flex">
                        <Button size="sm" variant="secondary">
                          <Download size={14} /> Download dataset
                        </Button>
                      </a>
                      <Button size="sm" variant="secondary" onClick={() => setDatasetTab('preparation')}>
                        <Sliders size={14} /> Preparation
                      </Button>
                      <Button size="sm" variant="primary" onClick={() => setDatasetTab('experiments')}>
                        <FlaskConical size={14} /> Train Models
                      </Button>
                      <Button size="sm" variant="ghost" onClick={() => setActiveDataset(null)}>
                        All datasets
                      </Button>
                    </div>
                  </div>

                  {/* Analysis tabs */}
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b" style={{ borderColor: 'var(--border)' }}>
                    <div className="flex flex-wrap gap-1">
                      {analysisTabs.map((t) => (
                        <button
                          key={t.id}
                          onClick={() => setDatasetTab(t.id)}
                          className="px-3.5 py-2 text-[13px] font-medium border-b-2 -mb-px cursor-pointer"
                          style={{
                            borderColor: datasetTab === t.id ? 'var(--accent)' : 'transparent',
                            color: datasetTab === t.id ? 'var(--accent)' : 'var(--text-secondary)',
                          }}
                        >
                          {t.label}
                        </button>
                      ))}
                    </div>
                    <div className="flex gap-1">
                      {(
                        [
                          ['preparation', 'Preparation'],
                          ['experiments', 'AutoML'],
                          ['exports', 'Exports'],
                        ] as const
                      ).map(([id, label]) => (
                        <button
                          key={id}
                          onClick={() => setDatasetTab(id)}
                          className="px-3 py-2 text-[12.5px] font-medium border-b-2 -mb-px cursor-pointer"
                          style={{
                            borderColor: datasetTab === id ? 'var(--accent-strong)' : 'transparent',
                            color: datasetTab === id ? 'var(--accent-strong)' : 'var(--text-muted)',
                          }}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>

                  {(datasetTab === 'overview' ||
                    datasetTab === 'preview' ||
                    datasetTab === 'quality' ||
                    datasetTab === 'statistics' ||
                    datasetTab === 'correlations') && (
                    <DatasetProfileView
                      profile={activeDataset}
                      section={datasetTab}
                      dark={dark}
                      onGoToPreparation={() => setDatasetTab('preparation')}
                      onGoToExperiment={() => setDatasetTab('experiments')}
                    />
                  )}

                  {datasetTab === 'eda' && (
                    <AutoEdaView profile={activeDataset} dark={dark} />
                  )}

                  {datasetTab === 'cleaning' && (
                    <CleaningAssistantView
                      profile={activeDataset}
                      onProfileUpdated={(next) => {
                        setActiveDataset(next)
                        void refreshLists()
                      }}
                    />
                  )}

                  {datasetTab === 'preparation' && (
                    <PreparationView
                      profile={activeDataset}
                      targetColumn={targetColumn}
                      excludedFeatures={excludedFeatures}
                      options={prepOptions}
                      onChangeExcluded={setExcludedFeatures}
                      onChangeOptions={setPrepOptions}
                      onContinueToExperiment={() => setDatasetTab('experiments')}
                    />
                  )}

                  {datasetTab === 'experiments' && (
                    <ExperimentSetupView
                      profile={activeDataset}
                      allDatasets={datasets}
                      targetColumn={targetColumn}
                      excludedFeatures={excludedFeatures}
                      preprocessingOptions={prepOptions}
                      onChangeTarget={setTargetColumn}
                      onChangeExcluded={setExcludedFeatures}
                      onChangePreprocessing={setPrepOptions}
                      onExperimentStarted={handleExperimentStarted}
                    />
                  )}

                  {datasetTab === 'exports' && <ExportsView experiment={latestDatasetExp} />}
                </>
              )}
            </div>
          )}

          {/* EXPERIMENTS */}
          {nav === 'experiments' && (
            <div className="space-y-5">
              {activeExperiment ? (
                <>
                  <div>
                    <Button size="sm" variant="ghost" onClick={() => setActiveExperiment(null)}>
                      ← Back to experiment history
                    </Button>
                  </div>
                  <ExperimentResultsView
                    experiment={activeExperiment}
                    events={activeEvents}
                    dark={dark}
                    onCancel={() => void api.cancelExperiment(activeExperiment.experiment_id)}
                    onRerun={() => void openDataset(activeExperiment.dataset_id, 'experiments')}
                    onOpenExperiment={(exp) => {
                      setActiveExperiment(exp)
                      setActiveEvents([])
                      void refreshLists()
                    }}
                  />
                </>
              ) : (
                <>
                  <SectionHeader
                    title="Experiments"
                    subtitle="Select 2–4 completed runs to compare side-by-side. Holdout results stay separated from CV scores."
                    action={
                      compareIds.length > 0 && (
                        <Button size="sm" variant="secondary" onClick={() => setCompareIds([])}>
                          Clear compare ({compareIds.length})
                        </Button>
                      )
                    }
                  />

                  {comparedExperiments.length >= 2 && (
                    <Panel className="p-5 space-y-4 animate-view-enter">
                      <div className="flex items-center gap-2 text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>
                        <GitCompare size={16} style={{ color: 'var(--accent)' }} />
                        Side-by-side comparison ({comparedExperiments.length} runs)
                      </div>
                      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-center">
                        <div className="lg:col-span-6 overflow-x-auto">
                          <table className="w-full text-left border-collapse text-[12px] tabular-nums">
                            <thead>
                              <tr style={{ backgroundColor: 'var(--surface-subtle)' }}>
                                <th className="px-2.5 py-2 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Run</th>
                                <th className="px-2.5 py-2 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Selected model</th>
                                <th className="px-2.5 py-2 border-b font-medium text-right" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>CV</th>
                                <th className="px-2.5 py-2 border-b font-medium text-right" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Holdout</th>
                              </tr>
                            </thead>
                            <tbody>
                              {comparedExperiments.map((exp) => {
                                const w = exp.models.find((m) => m.selected)
                                return (
                                  <tr key={exp.experiment_id} className="border-b last:border-b-0" style={{ borderColor: 'var(--border)' }}>
                                    <td className="px-2.5 py-2 font-mono-code" style={{ color: 'var(--accent)' }}>
                                      {exp.experiment_id.slice(0, 8)}
                                    </td>
                                    <td className="px-2.5 py-2 font-medium" style={{ color: 'var(--text)' }}>
                                      {w?.display_name ?? '—'}
                                    </td>
                                    <td className="px-2.5 py-2 text-right font-semibold">
                                      {exp.primary_metric}: {formatMetric(w?.validation_metrics[exp.primary_metric]?.value)}
                                    </td>
                                    <td className="px-2.5 py-2 text-right">
                                      {formatMetric(w?.holdout_metrics[exp.primary_metric]?.value)}
                                    </td>
                                  </tr>
                                )
                              })}
                            </tbody>
                          </table>
                        </div>
                        <div className="lg:col-span-6">
                          <PlotlyChart
                            data={[
                              {
                                type: 'bar',
                                name: 'CV score',
                                x: comparedExperiments.map((e) => `${e.experiment_id.slice(0, 6)} (${e.primary_metric})`),
                                y: comparedExperiments.map(
                                  (e) => e.models.find((m) => m.selected)?.validation_metrics[e.primary_metric]?.value ?? 0,
                                ),
                                marker: { color: dark ? '#3b82f6' : '#2563eb' },
                              },
                              {
                                type: 'bar',
                                name: 'Holdout score',
                                x: comparedExperiments.map((e) => `${e.experiment_id.slice(0, 6)} (${e.primary_metric})`),
                                y: comparedExperiments.map(
                                  (e) => e.models.find((m) => m.selected)?.holdout_metrics[e.primary_metric]?.value ?? 0,
                                ),
                                marker: { color: dark ? '#52525b' : '#a1a1aa' },
                              },
                            ]}
                            layout={{
                              barmode: 'group',
                              margin: { t: 20, r: 16, b: 44, l: 48 },
                              legend: { orientation: 'h', y: 1.15 },
                            }}
                            height={220}
                            dark={dark}
                            ariaLabel="Side by side experiment metric comparison"
                          />
                        </div>
                      </div>
                    </Panel>
                  )}

                  {experiments.length === 0 ? (
                    <EmptyState
                      icon={<FlaskConical size={20} />}
                      title="No experiments recorded yet"
                      description="Open a dataset, confirm your target column, and click Start Training."
                      action={
                        <Button variant="primary" onClick={() => setNav('datasets')}>
                          Open datasets
                        </Button>
                      }
                    />
                  ) : (
                    <Panel className="overflow-hidden">
                      <div className="overflow-x-auto">
                        <table className="w-full text-left border-collapse text-[13px] tabular-nums">
                          <thead>
                            <tr style={{ backgroundColor: 'var(--surface-subtle)' }}>
                              <th className="px-3 py-2.5 border-b font-medium w-9" style={{ borderColor: 'var(--border)' }} />
                              <th className="px-3 py-2.5 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>ID</th>
                              <th className="px-3 py-2.5 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Dataset / target</th>
                              <th className="px-3 py-2.5 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Task</th>
                              <th className="px-3 py-2.5 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Status</th>
                              <th className="px-3 py-2.5 border-b font-medium" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Selected model</th>
                              <th className="px-3 py-2.5 border-b font-medium text-right" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>CV score</th>
                              <th className="px-3 py-2.5 border-b font-medium text-right" style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>Created</th>
                              <th className="px-3 py-2.5 border-b font-medium w-10" style={{ borderColor: 'var(--border)' }} />
                            </tr>
                          </thead>
                          <tbody>
                            {experiments.map((exp) => {
                              const winner = exp.models.find((m) => m.selected)
                              const checked = compareIds.includes(exp.experiment_id)
                              return (
                                <tr
                                  key={exp.experiment_id}
                                  onClick={() => void openExperiment(exp.experiment_id)}
                                  className="dp-row-hover border-b last:border-b-0 cursor-pointer"
                                  style={{
                                    borderColor: 'var(--border)',
                                    backgroundColor: checked ? 'var(--accent-soft)' : 'transparent',
                                  }}
                                >
                                  <td className="px-3 py-2.5" onClick={(e) => toggleCompare(exp.experiment_id, e)}>
                                    {exp.status === 'COMPLETED' && (
                                      <input
                                        type="checkbox"
                                        checked={checked}
                                        onChange={() => {}}
                                        aria-label={`Compare experiment ${exp.experiment_id}`}
                                      />
                                    )}
                                  </td>
                                  <td className="px-3 py-2.5 font-mono-code font-medium" style={{ color: 'var(--accent)' }}>
                                    {exp.experiment_id}
                                  </td>
                                  <td className="px-3 py-2.5" style={{ color: 'var(--text)' }}>
                                    <span className="font-mono-code">{exp.dataset_filename}</span> →{' '}
                                    <span className="font-mono-code">{exp.config.target_column}</span>
                                  </td>
                                  <td className="px-3 py-2.5">
                                    <Badge>{exp.config.task_type}</Badge>
                                  </td>
                                  <td className="px-3 py-2.5">
                                    <Badge tone={exp.status === 'COMPLETED' ? 'success' : exp.status === 'FAILED' ? 'error' : 'warning'}>
                                      {exp.status}
                                    </Badge>
                                  </td>
                                  <td className="px-3 py-2.5" style={{ color: 'var(--text-secondary)' }}>
                                    {winner?.display_name ?? '—'}
                                  </td>
                                  <td className="px-3 py-2.5 text-right font-medium" style={{ color: 'var(--text)' }}>
                                    {winner
                                      ? `${exp.primary_metric}: ${formatMetric(winner.validation_metrics[exp.primary_metric]?.value)}`
                                      : '—'}
                                  </td>
                                  <td className="px-3 py-2.5 text-right" style={{ color: 'var(--text-muted)' }}>
                                    {formatRelativeDate(exp.created_at)}
                                  </td>
                                  <td className="px-3 py-2.5 text-right">
                                    <Button
                                      size="sm"
                                      variant="ghost"
                                      aria-label={`Delete experiment ${exp.experiment_id}`}
                                      onClick={(e) => void handleDeleteExperiment(exp.experiment_id, e)}
                                    >
                                      <Trash2 size={14} />
                                    </Button>
                                  </td>
                                </tr>
                              )
                            })}
                          </tbody>
                        </table>
                      </div>
                    </Panel>
                  )}
                </>
              )}
            </div>
          )}

          {/* COMBINE DATASETS */}
          {nav === 'combine' && (
            <DatasetCombineView
              datasets={datasets}
              onCombined={handleUploaded}
              onUploadMore={() => setNav('upload')}
            />
          )}

          {/* LIVE PREDICTION STUDIO */}
          {nav === 'predict' && (() => {
            const completedExps = experiments.filter((e) => e.status === 'COMPLETED')
            const chosen =
              completedExps.find((e) => e.experiment_id === predictExpId) ?? completedExps[0] ?? null
            if (!chosen) {
              return (
                <EmptyState
                  icon={<Sparkles size={18} />}
                  title="Train a model first to predict"
                  description="Upload a dataset, select your target column, and complete an AutoML experiment. Then return here to enter your own custom inputs and get live predictions."
                  action={
                    <Button variant="primary" onClick={() => setNav('datasets')}>
                      Go to Datasets
                    </Button>
                  }
                />
              )
            }
            return (
              <div className="space-y-4">
                <Panel className="p-4 flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <span className="text-[12.5px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                      Trained model:
                    </span>
                    <select
                      value={chosen.experiment_id}
                      onChange={(e) => setPredictExpId(e.target.value)}
                      className="rounded-md border px-2.5 py-1.5 text-[12.5px] font-mono-code"
                      style={{
                        backgroundColor: 'var(--surface-subtle)',
                        borderColor: 'var(--border-strong)',
                        color: 'var(--text)',
                      }}
                    >
                      {completedExps.map((e) => (
                        <option key={e.experiment_id} value={e.experiment_id}>
                          {e.dataset_filename} → {e.config.target_column} ({e.selected_model_name ?? e.experiment_id})
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="inline-flex rounded-md border p-0.5 text-[12px]" style={{ borderColor: 'var(--border)', backgroundColor: 'var(--surface-subtle)' }}>
                    {(['manual', 'batch'] as const).map((m) => (
                      <button
                        key={m}
                        onClick={() => setStudioMode(m)}
                        className="px-3 py-1 rounded font-medium cursor-pointer"
                        style={{
                          backgroundColor: studioMode === m ? 'var(--surface)' : 'transparent',
                          color: studioMode === m ? 'var(--text)' : 'var(--text-muted)',
                        }}
                      >
                        {m === 'manual' ? 'Manual inputs' : 'Batch CSV / XLSX'}
                      </button>
                    ))}
                  </div>
                </Panel>
                {studioMode === 'manual' ? (
                  <PredictPanel experiment={chosen} dark={dark} />
                ) : (
                  <BatchPredictPanel experiment={chosen} />
                )}
              </div>
            )
          })()}

          {/* MODEL LIBRARY */}
          {nav === 'models' && <ModelLibraryView />}

          {/* MODEL REGISTRY */}
          {nav === 'registry' && (
            <ModelRegistryView onOpenExperiment={(id) => void openExperiment(id)} />
          )}

          {/* NOTEBOOKS & COMMANDS */}
          {nav === 'notebooks' && <NotebookView experiments={experiments} />}

          {/* REPORTS */}
          {nav === 'reports' && (
            <ReportsView
              experiments={experiments}
              onOpenExperiment={(id) => void openExperiment(id)}
            />
          )}

          {/* DOCUMENTATION */}
          {nav === 'docs' && (
            <div className="space-y-5 max-w-3xl">
              <SectionHeader
                title="Documentation & methodology"
                subtitle="How DataPilot AI enforces transparency, reproducibility, and leakage-safe evaluation."
              />

              <Panel className="p-5 space-y-3 text-[13.5px] leading-relaxed">
                <div className="flex items-center gap-2 font-semibold text-[15px]" style={{ color: 'var(--text)' }}>
                  <ShieldCheck size={18} style={{ color: 'var(--accent)' }} /> Core principles
                </div>
                <ol className="list-decimal pl-5 space-y-1.5" style={{ color: 'var(--text-secondary)' }}>
                  <li><strong>No silent destructive transforms:</strong> raw uploads are stored immutably outside public directories. Outliers and duplicates are left untouched unless you opt in.</li>
                  <li><strong>No data leakage:</strong> the holdout set is split before any learned transform runs. Imputers, scalers, encoders, and optional IQR clippers fit strictly inside each CV training fold.</li>
                  <li><strong>No invented explanations:</strong> every explanation renders deterministically from a structured <code className="font-mono-code">OperationEvent</code> logged during execution.</li>
                  <li><strong>Reproducibility:</strong> every experiment records its SHA-256 fingerprint, config, seed, package versions, metrics, fitted pipeline, and standalone Jupyter notebook.</li>
                  <li><strong>Honest evaluation:</strong> selection uses cross-validation metrics only. Holdout scores are measured once after selection and never guarantee future production accuracy.</li>
                </ol>
              </Panel>

              <Panel className="p-5 space-y-2.5 text-[13px]">
                <h3 className="text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>
                  REST API endpoints (<code className="font-mono-code">/api/v1</code>)
                </h3>
                <ul className="space-y-1.5 font-mono-code text-[12px]" style={{ color: 'var(--text-secondary)' }}>
                  <li>GET /health</li>
                  <li>POST /api/v1/datasets · GET /api/v1/datasets · DELETE /api/v1/datasets/{'{id}'}</li>
                  <li>GET /api/v1/datasets/{'{id}'}/preview · /correlations · POST /target-check · /preparation-preview</li>
                  <li>GET /api/v1/models · POST /api/v1/experiments · GET /api/v1/experiments/{'{id}'}</li>
                  <li>POST /api/v1/experiments/{'{id}'}/predict · /cancel · DELETE /api/v1/experiments/{'{id}'}</li>
                  <li>GET /api/v1/experiments/{'{id}'}/notebook · /notebook/download · /events · /leaderboard · /artifacts</li>
                  <li>GET /api/v1/artifacts/{'{id}'}/download</li>
                </ul>
              </Panel>

              <AlertBox tone="warning" title="Security reminder">
                Do not upload untrusted pickle/joblib files. Exported <code>.joblib</code> pipelines are executable serialization formats and should only be loaded from trusted sources.
              </AlertBox>
            </div>
          )}

          {/* SETTINGS */}
          {nav === 'settings' && (
            <div className="space-y-5 max-w-3xl">
              <SectionHeader
                title="Settings"
                subtitle="Workspace preferences, storage backup/restore, and active runtime resource limits."
              />

              <BackupPanel onRestored={() => void refreshLists()} />

              <Panel className="p-5 space-y-4">
                <h3 className="text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>
                  Appearance
                </h3>
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <div className="text-[13.5px] font-medium" style={{ color: 'var(--text)' }}>
                      Interface theme
                    </div>
                    <div className="text-[12px]" style={{ color: 'var(--text-muted)' }}>
                      Neutral carbon dark mode (default) or crisp light mode.
                    </div>
                  </div>
                  <div
                    className="inline-flex rounded-lg border p-0.5 text-[12.5px]"
                    style={{ borderColor: 'var(--border)', backgroundColor: 'var(--surface-subtle)' }}
                  >
                    <button
                      onClick={() => setDark(true)}
                      className="px-3 py-1.5 rounded-md font-medium cursor-pointer"
                      style={{
                        backgroundColor: dark ? 'var(--surface)' : 'transparent',
                        color: dark ? 'var(--text)' : 'var(--text-muted)',
                      }}
                    >
                      Dark
                    </button>
                    <button
                      onClick={() => setDark(false)}
                      className="px-3 py-1.5 rounded-md font-medium cursor-pointer"
                      style={{
                        backgroundColor: !dark ? 'var(--surface)' : 'transparent',
                        color: !dark ? 'var(--text)' : 'var(--text-muted)',
                      }}
                    >
                      Light
                    </button>
                  </div>
                </div>
              </Panel>

              <Panel className="p-5 space-y-3">
                <h3 className="text-[14.5px] font-semibold" style={{ color: 'var(--text)' }}>
                  Active server limits
                </h3>
                {health ? (
                  <dl className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-[13px] tabular-nums">
                    {[
                      ['Max upload size', `${health.limits.max_upload_mb} MB`],
                      ['Max rows', health.limits.max_rows.toLocaleString()],
                      ['Max columns', String(health.limits.max_cols)],
                      ['Default budget', `${health.limits.default_budget_seconds} s`],
                    ].map(([label, val]) => (
                      <div
                        key={label}
                        className="rounded-lg border p-3"
                        style={{ backgroundColor: 'var(--surface-subtle)', borderColor: 'var(--border)' }}
                      >
                        <dt className="text-[11.5px]" style={{ color: 'var(--text-muted)' }}>{label}</dt>
                        <dd className="font-mono-code font-semibold mt-0.5" style={{ color: 'var(--text)' }}>{val}</dd>
                      </div>
                    ))}
                  </dl>
                ) : (
                  <AlertBox tone="warning">Backend API is offline; cannot read active server limits.</AlertBox>
                )}
              </Panel>
            </div>
          )}
        </main>
      </div>

      {/* Toast notifications */}
      <div className="fixed bottom-4 right-4 z-50 space-y-2 max-w-sm" aria-live="polite">
        {toasts.map((t) => (
          <div
            key={t.id}
            className="animate-toast-in rounded-xl border px-4 py-2.5 text-[13px] font-medium flex items-center gap-2.5"
            style={{
              backgroundColor: 'var(--surface)',
              borderColor:
                t.tone === 'success'
                  ? 'var(--success)'
                  : t.tone === 'error'
                    ? 'var(--error)'
                    : 'var(--accent-border)',
              color: 'var(--text)',
              boxShadow: 'var(--shadow-md)',
            }}
          >
            <span
              className="h-2 w-2 rounded-full shrink-0"
              style={{
                backgroundColor:
                  t.tone === 'success'
                    ? 'var(--success)'
                    : t.tone === 'error'
                      ? 'var(--error)'
                      : 'var(--accent)',
              }}
            />
            <span>{t.text}</span>
          </div>
        ))}
      </div>
    </div>
  )
}
