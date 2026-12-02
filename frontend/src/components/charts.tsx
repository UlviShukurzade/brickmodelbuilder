import { useEffect, useRef, useState } from 'react'
import type { Insights } from '../api'

export const CLASS_COLORS = ['#ff6b6b', '#4ecb71', '#5b8def', '#f2b33d', '#a77bff', '#2fbfd0', '#ee6aa7', '#f4834a', '#9bd14b', '#8d9bb5']

function useWidth<T extends HTMLElement>(): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null)
  const [w, setW] = useState(400)
  useEffect(() => {
    if (!ref.current) return
    const ro = new ResizeObserver(([e]) => setW(Math.max(120, e.contentRect.width)))
    ro.observe(ref.current)
    return () => ro.disconnect()
  }, [])
  return [ref, w]
}

export type Series = { name: string; color: string; points: [number, number][]; dashed?: boolean; dots?: boolean }

function niceTicks(lo: number, hi: number, n = 4): number[] {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return []
  if (hi - lo < 1e-12) return [lo]
  const step0 = (hi - lo) / n
  const mag = Math.pow(10, Math.floor(Math.log10(step0)))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) ?? step0
  const out: number[] = []
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(+v.toFixed(10))
  return out
}

export function LineChart({
  series,
  height = 200,
  yFormat = (v: number) => v.toFixed(2),
  xLabel = 'epoch',
  yMin,
  yMax,
  logY,
}: {
  series: Series[]
  height?: number
  yFormat?: (v: number) => string
  xLabel?: string
  yMin?: number
  yMax?: number
  logY?: boolean
}) {
  const [ref, width] = useWidth<HTMLDivElement>()
  const [hover, setHover] = useState<number | null>(null)
  const pad = { l: 46, r: 12, t: 10, b: 26 }
  const all = series.flatMap((s) => s.points)
  const tf = (v: number) => (logY ? Math.log10(Math.max(v, 1e-6)) : v)
  if (!all.length) {
    return (
      <div ref={ref} className="chart-empty" style={{ height }}>
        Waiting for data…
      </div>
    )
  }
  const xs = all.map((p) => p[0])
  const ys = all.map((p) => tf(p[1]))
  const x0 = Math.min(0, ...xs)
  const x1 = Math.max(...xs, x0 + 1e-6)
  let y0 = yMin !== undefined ? tf(yMin) : Math.min(...ys)
  let y1 = yMax !== undefined ? tf(yMax) : Math.max(...ys)
  if (y1 - y0 < 1e-9) {
    y0 -= 0.5
    y1 += 0.5
  }
  const span = y1 - y0
  if (yMin === undefined) y0 -= span * 0.06
  if (yMax === undefined) y1 += span * 0.06
  const W = width
  const H = height
  const sx = (x: number) => pad.l + ((x - x0) / (x1 - x0)) * (W - pad.l - pad.r)
  const sy = (y: number) => pad.t + (1 - (tf(y) - y0) / (y1 - y0)) * (H - pad.t - pad.b)
  const yt = logY ? niceTicks(y0, y1).map((v) => Math.pow(10, v)) : niceTicks(y0, y1)
  // integer epochs only, and keep the right end clear for the axis name
  const xt = niceTicks(x0, x1, Math.max(2, Math.floor(W / 90))).filter(
    (v) => (Number.isInteger(v) || x1 - x0 < 4) && sx(v) < W - pad.r - 44,
  )

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    const x = x0 + ((e.clientX - r.left - pad.l) / (W - pad.l - pad.r)) * (x1 - x0)
    setHover(Math.max(x0, Math.min(x1, x)))
  }
  const nearest = (s: Series, x: number) =>
    s.points.reduce<[number, number] | null>((b, p) => (!b || Math.abs(p[0] - x) < Math.abs(b[0] - x) ? p : b), null)

  return (
    <div ref={ref} className="chart">
      <svg width={W} height={H} onMouseMove={onMove} onMouseLeave={() => setHover(null)}>
        {yt.map((v) => (
          <g key={v}>
            <line x1={pad.l} x2={W - pad.r} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={pad.l - 6} y={sy(v) + 3} className="tick" textAnchor="end">
              {yFormat(v)}
            </text>
          </g>
        ))}
        {xt.map((v) => (
          <text key={v} x={sx(v)} y={H - 8} className="tick" textAnchor="middle">
            {v}
          </text>
        ))}
        <text x={W - pad.r} y={H - 8} className="tick axis-name" textAnchor="end">
          {xLabel}
        </text>
        {series.map((s) => (
          <g key={s.name}>
            <path
              d={s.points.map((p, i) => `${i ? 'L' : 'M'}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join('')}
              fill="none"
              stroke={s.color}
              strokeWidth={s.dots ? 2 : 1.6}
              strokeDasharray={s.dashed ? '4 3' : undefined}
              strokeLinejoin="round"
              opacity={s.dots ? 1 : 0.9}
            />
            {s.dots && s.points.map((p, i) => <circle key={i} cx={sx(p[0])} cy={sy(p[1])} r={2.6} fill={s.color} />)}
          </g>
        ))}
        {hover !== null && (
          <g>
            <line x1={sx(hover)} x2={sx(hover)} y1={pad.t} y2={H - pad.b} className="crosshair" />
            {series.map((s) => {
              const p = nearest(s, hover)
              return p ? <circle key={s.name} cx={sx(p[0])} cy={sy(p[1])} r={3.5} fill={s.color} stroke="#0f1115" /> : null
            })}
          </g>
        )}
      </svg>
      <div className="legend">
        {series.map((s) => {
          const p = hover !== null ? nearest(s, hover) : s.points[s.points.length - 1]
          return (
            <span key={s.name}>
              <i style={{ background: s.color }} className={s.dashed ? 'dashed' : ''} />
              {s.name}
              {p && <b>{yFormat(p[1])}</b>}
            </span>
          )
        })}
      </div>
    </div>
  )
}

export function Boundary({ data, classNames }: { data: NonNullable<Insights['boundary']>; classNames?: string[] }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const size = 280
  useEffect(() => {
    const c = ref.current
    if (!c) return
    const ctx = c.getContext('2d')!
    const { res, cls, conf, extent, points } = data
    const img = ctx.createImageData(res, res)
    for (let j = 0; j < res; j++) {
      for (let i = 0; i < res; i++) {
        const k = j * res + i
        const hex = CLASS_COLORS[cls[k] % CLASS_COLORS.length]
        const a = 0.15 + 0.5 * Math.max(0, (conf[k] - 0.34) / 0.66)
        const row = res - 1 - j // y grows upward
        const o = (row * res + i) * 4
        img.data[o] = parseInt(hex.slice(1, 3), 16)
        img.data[o + 1] = parseInt(hex.slice(3, 5), 16)
        img.data[o + 2] = parseInt(hex.slice(5, 7), 16)
        img.data[o + 3] = Math.round(a * 255)
      }
    }
    const off = document.createElement('canvas')
    off.width = res
    off.height = res
    off.getContext('2d')!.putImageData(img, 0, 0)
    ctx.clearRect(0, 0, size, size)
    ctx.fillStyle = '#12151b'
    ctx.fillRect(0, 0, size, size)
    ctx.imageSmoothingEnabled = true
    ctx.drawImage(off, 0, 0, size, size)
    const [x0, x1, y0, y1] = extent
    for (const [x, y, c] of points) {
      const px = ((x - x0) / (x1 - x0)) * size
      const py = (1 - (y - y0) / (y1 - y0)) * size
      ctx.beginPath()
      ctx.arc(px, py, 2.6, 0, Math.PI * 2)
      ctx.fillStyle = CLASS_COLORS[c % CLASS_COLORS.length]
      ctx.fill()
      ctx.lineWidth = 0.8
      ctx.strokeStyle = 'rgba(0,0,0,0.6)'
      ctx.stroke()
    }
  }, [data])
  return (
    <div className="boundary">
      <canvas ref={ref} width={size} height={size} />
      {classNames && (
        <div className="legend">
          {classNames.map((n, i) => (
            <span key={n}>
              <i style={{ background: CLASS_COLORS[i % CLASS_COLORS.length] }} />
              {n}
            </span>
          ))}
        </div>
      )}
    </div>
  )
}

export function Confusion({ data }: { data: NonNullable<Insights['confusion']> }) {
  const { labels, matrix } = data
  if (!labels?.length) return null
  const rowSums = matrix.map((r) => r.reduce((a, b) => a + b, 0) || 1)
  const small = labels.length > 10
  return (
    <div className={`confusion ${small ? 'small' : ''}`}>
      <div className="cm-grid" style={{ gridTemplateColumns: `auto repeat(${labels.length}, 1fr)` }}>
        <div className="cm-corner">true ↓ / pred →</div>
        {labels.map((l) => (
          <div key={l} className="cm-head" title={l}>
            {l}
          </div>
        ))}
        {matrix.map((row, i) => (
          <div key={i} style={{ display: 'contents' }}>
            <div className="cm-row" title={labels[i]}>
              {labels[i]}
            </div>
            {row.map((v, j) => {
              const f = v / rowSums[i]
              const diag = i === j
              return (
                <div
                  key={j}
                  className="cm-cell"
                  title={`true ${labels[i]}, predicted ${labels[j]}: ${v}`}
                  style={{
                    background: diag ? `rgba(69,196,134,${0.12 + f * 0.8})` : f > 0 ? `rgba(255,107,107,${0.1 + f * 1.6})` : 'transparent',
                  }}
                >
                  {v > 0 ? v : ''}
                </div>
              )
            })}
          </div>
        ))}
      </div>
    </div>
  )
}

export function Scatter({ data }: { data: NonNullable<Insights['pred_vs_actual']> }) {
  const [ref, width] = useWidth<HTMLDivElement>()
  const W = Math.min(width, 360)
  const H = W
  const pad = 34
  const all = [...data.pred, ...data.actual]
  const lo = Math.min(...all)
  const hi = Math.max(...all)
  const s = (v: number) => pad + ((v - lo) / (hi - lo || 1)) * (W - 2 * pad)
  const t = (v: number) => H - pad - ((v - lo) / (hi - lo || 1)) * (H - 2 * pad)
  return (
    <div ref={ref} className="chart">
      <svg width={W} height={H}>
        <line x1={s(lo)} y1={t(lo)} x2={s(hi)} y2={t(hi)} className="crosshair" />
        {data.actual.map((a, i) => (
          <circle key={i} cx={s(a)} cy={t(data.pred[i])} r={2.4} fill="#5b8def" opacity={0.7} />
        ))}
        <text x={W / 2} y={H - 8} className="tick" textAnchor="middle">
          actual
        </text>
        <text x={10} y={H / 2} className="tick" textAnchor="middle" transform={`rotate(-90 10 ${H / 2})`}>
          predicted
        </text>
      </svg>
    </div>
  )
}
