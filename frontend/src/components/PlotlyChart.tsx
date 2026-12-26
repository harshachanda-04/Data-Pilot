import React, { useEffect, useRef } from 'react'
import Plotly from 'plotly.js-dist-min'

export interface PlotlyChartProps {
  data: Record<string, unknown>[]
  layout?: Record<string, unknown>
  height?: number
  className?: string
  dark?: boolean
  ariaLabel?: string
}

export const PlotlyChart: React.FC<PlotlyChartProps> = ({
  data,
  layout = {},
  height = 280,
  className = '',
  dark = false,
  ariaLabel,
}) => {
  const containerRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const el = containerRef.current
    if (!el) return

    const fg = dark ? '#f4f4f5' : '#18181b'
    const muted = dark ? '#71717a' : '#71717a'
    const grid = dark ? '#27272a' : '#e4e4e7'

    const baseLayout: Record<string, unknown> = {
      autosize: true,
      height,
      margin: { t: 28, r: 20, b: 44, l: 52 },
      paper_bgcolor: 'transparent',
      plot_bgcolor: 'transparent',
      font: {
        family: 'Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif',
        color: fg,
        size: 12,
      },
      xaxis: {
        gridcolor: grid,
        linecolor: grid,
        tickfont: { color: muted, size: 11 },
        zerolinecolor: grid,
      },
      yaxis: {
        gridcolor: grid,
        linecolor: grid,
        tickfont: { color: muted, size: 11 },
        zerolinecolor: grid,
      },
      hoverlabel: {
        bgcolor: dark ? '#1f2937' : '#111827',
        font: { color: '#f9fafb', size: 12 },
        bordercolor: 'transparent',
      },
    }

    const mergedLayout = {
      ...baseLayout,
      ...layout,
      xaxis: { ...(baseLayout.xaxis as object), ...((layout.xaxis as object) || {}) },
      yaxis: { ...(baseLayout.yaxis as object), ...((layout.yaxis as object) || {}) },
      margin: { ...(baseLayout.margin as object), ...((layout.margin as object) || {}) },
    }

    Plotly.react(el, data as Plotly.Data[], mergedLayout as Partial<Plotly.Layout>, {
      displayModeBar: false,
      responsive: true,
    })

    const observer = new ResizeObserver(() => {
      if (containerRef.current) {
        Plotly.Plots.resize(containerRef.current)
      }
    })
    observer.observe(el)

    return () => {
      observer.disconnect()
      if (containerRef.current) {
        Plotly.purge(containerRef.current)
      }
    }
  }, [data, layout, height, dark])

  return (
    <div
      ref={containerRef}
      className={className}
      style={{ width: '100%', minHeight: height }}
      role="img"
      aria-label={ariaLabel}
    />
  )
}
