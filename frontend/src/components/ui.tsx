import React from 'react'

export const Panel: React.FC<{
  children: React.ReactNode
  className?: string
  interactive?: boolean
}> = ({ children, className = '', interactive = false }) => (
  <div
    className={`rounded-md border surface-card ${interactive ? 'surface-card-interactive' : ''} ${className}`}
  >
    {children}
  </div>
)

export const SectionHeader: React.FC<{
  title: string
  subtitle?: string
  action?: React.ReactNode
}> = ({ title, subtitle, action }) => (
  <div className="flex flex-wrap items-end justify-between gap-3 mb-4">
    <div>
      <h2 className="text-[16px] font-semibold tracking-[-0.015em]" style={{ color: 'var(--text)' }}>
        {title}
      </h2>
      {subtitle && (
        <p className="text-[12.5px] mt-0.5" style={{ color: 'var(--text-secondary)' }}>
          {subtitle}
        </p>
      )}
    </div>
    {action && <div className="flex items-center gap-2">{action}</div>}
  </div>
)

type BadgeTone = 'neutral' | 'accent' | 'success' | 'warning' | 'error'

export const Badge: React.FC<{
  children: React.ReactNode
  tone?: BadgeTone
  mono?: boolean
}> = ({ children, tone = 'neutral', mono = false }) => {
  const styles: Record<BadgeTone, React.CSSProperties> = {
    neutral: {
      backgroundColor: 'var(--surface-subtle)',
      color: 'var(--text-secondary)',
      borderColor: 'var(--border)',
    },
    accent: {
      backgroundColor: 'var(--accent-soft)',
      color: 'var(--accent-strong)',
      borderColor: 'var(--accent-border)',
    },
    success: {
      backgroundColor: 'var(--success-soft)',
      color: 'var(--success)',
      borderColor: 'rgba(34, 197, 94, 0.25)',
    },
    warning: {
      backgroundColor: 'var(--warning-soft)',
      color: 'var(--warning)',
      borderColor: 'rgba(234, 179, 8, 0.25)',
    },
    error: {
      backgroundColor: 'var(--error-soft)',
      color: 'var(--error)',
      borderColor: 'rgba(239, 68, 68, 0.25)',
    },
  }
  return (
    <span
      className={`inline-flex items-center gap-1 rounded px-1.5 py-[2px] text-[11px] font-medium leading-tight border ${
        mono ? 'font-mono-code' : ''
      }`}
      style={styles[tone]}
    >
      {children}
    </span>
  )
}

export const Button: React.FC<
  React.ButtonHTMLAttributes<HTMLButtonElement> & {
    variant?: 'primary' | 'secondary' | 'ghost' | 'danger'
    size?: 'sm' | 'md'
  }
> = ({ variant = 'secondary', size = 'md', className = '', style, ...rest }) => {
  const pad = size === 'sm' ? 'px-2.5 py-1.5 text-[12px]' : 'px-3.5 py-2 text-[13px]'
  const variantClass =
    variant === 'primary' ? 'dp-btn-primary' : variant === 'secondary' ? 'dp-btn-secondary' : ''
  const variantStyle: Record<string, React.CSSProperties> = {
    primary: {
      backgroundColor: 'var(--primary-bg)',
      color: 'var(--primary-ink)',
      borderColor: 'var(--primary-bg)',
    },
    secondary: {
      backgroundColor: 'var(--surface)',
      color: 'var(--text)',
      borderColor: 'var(--border-strong)',
    },
    ghost: {
      backgroundColor: 'transparent',
      color: 'var(--text-secondary)',
      borderColor: 'transparent',
    },
    danger: {
      backgroundColor: 'var(--error-soft)',
      color: 'var(--error)',
      borderColor: 'rgba(239, 68, 68, 0.25)',
    },
  }

  return (
    <button
      {...rest}
      className={`dp-btn ${variantClass} inline-flex items-center justify-center gap-1.5 rounded-md border font-medium cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed ${pad} ${className}`}
      style={{ ...variantStyle[variant], ...style }}
    />
  )
}

export const StatCard: React.FC<{
  label: string
  value: string | number
  detail?: string
}> = ({ label, value, detail }) => (
  <Panel className="px-4 py-3">
    <div className="text-[11.5px] font-medium" style={{ color: 'var(--text-muted)' }}>
      {label}
    </div>
    <div className="text-[20px] font-semibold tracking-[-0.02em] tabular-nums mt-0.5" style={{ color: 'var(--text)' }}>
      {value}
    </div>
    {detail && (
      <div className="text-[11.5px] mt-0.5 tabular-nums truncate" style={{ color: 'var(--text-secondary)' }}>
        {detail}
      </div>
    )}
  </Panel>
)

export const EmptyState: React.FC<{
  icon: React.ReactNode
  title: string
  description: string
  action?: React.ReactNode
}> = ({ icon, title, description, action }) => (
  <Panel className="px-6 py-10 text-center">
    <div
      className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-md border"
      style={{
        backgroundColor: 'var(--surface-subtle)',
        borderColor: 'var(--border)',
        color: 'var(--text-muted)',
      }}
    >
      {icon}
    </div>
    <h3 className="text-[14px] font-semibold" style={{ color: 'var(--text)' }}>
      {title}
    </h3>
    <p className="text-[12.5px] max-w-md mx-auto mt-1" style={{ color: 'var(--text-secondary)' }}>
      {description}
    </p>
    {action && <div className="mt-4 flex justify-center gap-2">{action}</div>}
  </Panel>
)

export const AlertBox: React.FC<{
  tone: 'info' | 'warning' | 'error' | 'success'
  title?: string
  children: React.ReactNode
  className?: string
}> = ({ tone, title, children, className = '' }) => {
  const map: Record<string, { bg: string; color: string; border: string }> = {
    info: { bg: 'var(--surface-subtle)', color: 'var(--text-secondary)', border: 'var(--border-strong)' },
    warning: { bg: 'var(--warning-soft)', color: 'var(--warning)', border: 'rgba(234, 179, 8, 0.28)' },
    error: { bg: 'var(--error-soft)', color: 'var(--error)', border: 'rgba(239, 68, 68, 0.28)' },
    success: { bg: 'var(--success-soft)', color: 'var(--success)', border: 'rgba(34, 197, 94, 0.28)' },
  }
  const c = map[tone]
  return (
    <div
      className={`rounded-md border px-3.5 py-2.5 text-[12.5px] leading-relaxed ${className}`}
      style={{
        backgroundColor: c.bg,
        borderColor: c.border,
        color: tone === 'info' ? 'var(--text)' : c.color,
      }}
      role={tone === 'error' ? 'alert' : undefined}
    >
      {title && <div className="font-semibold mb-0.5">{title}</div>}
      <div>{children}</div>
    </div>
  )
}
