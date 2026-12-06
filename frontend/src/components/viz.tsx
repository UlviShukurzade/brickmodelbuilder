// Pictures of the numbers flowing through a model: feature maps, sequences, vectors,
// attention and predictions. Values arrive as int8 (see api.ts) and are drawn with one
// diverging color scale everywhere: blue = negative, dark = zero, orange = positive.

import { memo, useEffect, useMemo, useRef, useState } from 'react'
import type {
  AttentionViz,
  CurveViz,
  PatchMapViz,
  EmbeddingViz,
  FiltersViz,
  GridViz,
  MapsViz,
  PlaneInfo,
  PreviewExample,
  WhyViz,
  PreviewNode,
  PreviewPrediction,
  TensorStats,
  VectorViz,
  Viz,
} from '../api'

// ---------------------------------------------------------------- decoding & color
const decoded = new WeakMap<object, Uint8Array>()
function bytes(obj: { data?: string }): Uint8Array {
  let b = decoded.get(obj)
  if (!b) {
    const s = atob(obj.data ?? '')
    b = new Uint8Array(s.length)
    for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i)
    decoded.set(obj, b)
  }
  return b
}
const int8 = (obj: { data?: string }) => new Int8Array(bytes(obj).buffer)

type RGB = [number, number, number]
const ZERO: RGB = [24, 28, 37]
const POS: [RGB, RGB] = [[214, 96, 42], [255, 226, 166]]
const NEG: [RGB, RGB] = [[56, 108, 214], [188, 214, 255]]
const mix = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]

/** t in [-1, 1] -> color */
export function divColor(t: number): RGB {
  const a = Math.min(1, Math.abs(t)) ** 0.75
  const [mid, full] = t >= 0 ? POS : NEG
  return a < 0.5 ? mix(ZERO, mid, a / 0.5) : mix(mid, full, (a - 0.5) / 0.5)
}
const LUT = (() => {
  const t = new Uint8ClampedArray(256 * 3)
  for (let q = -128; q <= 127; q++) {
    const c = divColor(q / 127)
    t.set(c, (q + 128) * 3)
  }
  return t
})()
const css = (c: RGB) => `rgb(${c.map(Math.round).join(',')})`

// ---------------------------------------------------------------- pixel canvas
type Painter = (px: Uint8ClampedArray, w: number, h: number) => void

function Pixels({ w, h, cssW, cssH, paint, title, onMove, onLeave, smooth }: {
  w: number
  h: number
  cssW: number
  cssH: number
  paint: Painter
  smooth?: boolean
  title?: string
  onMove?: (x: number, y: number) => void
  onLeave?: () => void
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const ctx = ref.current?.getContext('2d')
    if (!ctx || w < 1 || h < 1) return
    const img = ctx.createImageData(w, h)
    paint(img.data, w, h)
    ctx.putImageData(img, 0, 0)
  }, [w, h, paint])
  return (
    <canvas
      ref={ref}
      width={Math.max(1, w)}
      height={Math.max(1, h)}
      className={smooth ? 'pixels smooth' : 'pixels'}
      style={{ width: cssW, height: cssH }}
      title={title}
      onMouseMove={
        onMove &&
        ((e) => {
          const r = e.currentTarget.getBoundingClientRect()
          onMove(Math.floor(((e.clientX - r.left) / r.width) * w), Math.floor(((e.clientY - r.top) / r.height) * h))
        })
      }
      onMouseLeave={onLeave}
    />
  )
}

const put = (px: Uint8ClampedArray, i: number, q: number) => {
  const o = (q + 128) * 3
  px[i] = LUT[o]
  px[i + 1] = LUT[o + 1]
  px[i + 2] = LUT[o + 2]
  px[i + 3] = 255
}

/** Fit a w×h picture inside maxW×maxH, using whole-number zoom when it's small. */
function fit(w: number, h: number, maxW: number, maxH: number): [number, number] {
  let s = Math.min(maxW / w, maxH / h)
  if (s > 1) s = Math.floor(s)
  return [Math.max(1, Math.round(w * s)), Math.max(1, Math.round(h * s))]
}

// ---------------------------------------------------------------- feature maps
const GAP = 1

function MapsView({ viz, max, cols, width, maxH, smooth }: { viz: MapsViz; max: number; cols: number; width: number; maxH?: number; smooth?: boolean }) {
  const k = Math.min(max, viz.shown)
  const c = Math.min(cols, k)
  const rows = Math.ceil(k / c)
  const W = c * viz.w + (c - 1) * GAP
  const H = rows * viz.h + (rows - 1) * GAP
  const paint = useMemo<Painter>(() => {
    const q = int8(viz)
    const { w, h } = viz
    return (px) => {
      for (let m = 0; m < k; m++) {
        const ox = (m % c) * (w + GAP)
        const oy = Math.floor(m / c) * (h + GAP)
        for (let y = 0; y < h; y++)
          for (let x = 0; x < w; x++) put(px, ((oy + y) * W + ox + x) * 4, q[m * h * w + y * w + x])
      }
    }
  }, [viz, k, c, W])
  const [cw, ch] = fit(W, H, width, maxH ?? width)
  return <Pixels w={W} h={H} cssW={cw} cssH={ch} paint={paint} smooth={smooth} />
}

// ---------------------------------------------------------------- 2-D data: the whole plane
const PALETTE: RGB[] = [[91, 141, 239], [242, 153, 74], [69, 196, 134], [238, 106, 167], [167, 123, 255], [47, 191, 208], [242, 200, 70], [160, 170, 190]]
const NAMED: Record<string, RGB> = {
  red: [235, 87, 87], green: [76, 190, 120], blue: [80, 140, 240], orange: [242, 153, 74], yellow: [240, 205, 70],
  purple: [160, 110, 230], pink: [236, 110, 170], cyan: [60, 200, 215], gray: [150, 156, 170], grey: [150, 156, 170],
}
/** One color per class. Classes named after colors get their own color, so "red" is never drawn blue. */
export function classColors(labels: string[]): RGB[] {
  const named = labels.map((l) => NAMED[l.trim().toLowerCase()])
  if (labels.length && named.every(Boolean) && new Set(labels.map((l) => l.toLowerCase())).size === labels.length) return named
  return labels.map((_, i) => PALETTE[i % PALETTE.length])
}
export const cssColor = css
const PLANE_BG: RGB = [14, 16, 22]

/** The input plane: optionally the model's guess at every spot, the data on top, and one example ringed. */
export function PlaneView({ plane, size, decision = true, marker, every = 1 }: {
  plane: PlaneInfo
  size: number
  decision?: boolean
  marker?: number[] | null
  every?: number
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const cv = ref.current
    const ctx = cv?.getContext('2d')
    if (!cv || !ctx) return
    const dpr = window.devicePixelRatio || 1
    const S = Math.round(size * dpr)
    cv.width = S
    cv.height = S
    const colors = classColors(plane.labels)
    ctx.fillStyle = css(PLANE_BG)
    ctx.fillRect(0, 0, S, S)
    const d = decision ? plane.decision : null
    if (d) {
      const n = plane.res
      const cls = bytes({ data: d.cls })
      const conf = bytes({ data: d.conf })
      const off = document.createElement('canvas')
      off.width = n
      off.height = n
      const octx = off.getContext('2d')!
      const img = octx.createImageData(n, n)
      const k = Math.max(2, plane.labels.length)
      for (let i = 0; i < n * n; i++) {
        const sure = Math.max(0, Math.min(1, (conf[i] / 255 - 1 / k) / (1 - 1 / k)))
        const c = mix(PLANE_BG, colors[cls[i]] ?? [128, 128, 128], 0.12 + 0.5 * sure)
        img.data.set([c[0], c[1], c[2], 255], i * 4)
      }
      octx.putImageData(img, 0, 0)
      ctx.imageSmoothingEnabled = true
      ctx.drawImage(off, 0, 0, S, S)
    }
    const [x0, x1, y0, y1] = plane.extent
    const X = (x: number) => ((x - x0) / (x1 - x0)) * S
    const Y = (y: number) => ((y1 - y) / (y1 - y0)) * S
    const r = Math.max(1.2 * dpr, S / 80)
    ctx.lineWidth = Math.max(0.6, r / 3)
    ctx.strokeStyle = 'rgba(0,0,0,.75)'
    plane.points.forEach(([x, y, c], i) => {
      if (i % every) return
      ctx.beginPath()
      ctx.arc(X(x), Y(y), r, 0, Math.PI * 2)
      ctx.fillStyle = css(colors[c] ?? [200, 200, 200])
      ctx.fill()
      ctx.stroke()
    })
    if (marker && marker.length === 2) {
      ctx.beginPath()
      ctx.arc(X(marker[0]), Y(marker[1]), r * 2.6, 0, Math.PI * 2)
      ctx.lineWidth = Math.max(1.5, r * 0.8)
      ctx.strokeStyle = '#fff'
      ctx.stroke()
    }
  }, [plane, size, decision, marker, every])
  return <canvas ref={ref} className="plane" style={{ width: size, height: size }} />
}

export function ClassLegend({ labels }: { labels: string[] }) {
  const colors = classColors(labels)
  return (
    <div className="legend">
      {labels.map((l, i) => (
        <span key={l}>
          <i className="dot" style={{ background: css(colors[i]) }} /> {l}
        </span>
      ))}
    </div>
  )
}

/** One unit's output over the whole plane, with the current example ringed. */
function UnitMap({ viz, m, size, marker, extent }: { viz: MapsViz; m: number; size: number; marker?: number[] | null; extent: number[] }) {
  const paint = useMemo<Painter>(() => {
    const q = int8(viz)
    const n = viz.h * viz.w
    return (px) => {
      for (let i = 0; i < n; i++) put(px, i * 4, q[m * n + i])
    }
  }, [viz, m])
  const [x0, x1, y0, y1] = extent
  const dead = viz.scales && viz.scales[m] <= 1e-6
  return (
    <div className={`unit-map ${dead ? 'dead' : ''}`} title={dead ? `Unit ${m + 1}: zero everywhere (dead)` : `Unit ${m + 1}`}>
      <Pixels w={viz.w} h={viz.h} cssW={size} cssH={size} paint={paint} smooth />
      {marker && marker.length === 2 && (
        <i className="unit-marker" style={{ left: `${((marker[0] - x0) / (x1 - x0)) * 100}%`, top: `${((y1 - marker[1]) / (y1 - y0)) * 100}%` }} />
      )}
    </div>
  )
}

/** Every unit of one brick over the whole plane (Inspector). */
export function PlaneMaps({ viz, plane, marker }: { viz: MapsViz; plane: PlaneInfo; marker?: number[] | null }) {
  const k = viz.shown
  const size = k <= 4 ? 120 : k <= 9 ? 82 : 60
  return (
    <div className="viz-large">
      <div className="plane-maps" style={{ gridTemplateColumns: `repeat(${k <= 4 ? Math.min(k, 2) : k <= 9 ? 3 : 4}, ${size}px)` }}>
        {Array.from({ length: k }, (_, m) => (
          <UnitMap key={m} viz={viz} m={m} size={size} marker={marker} extent={plane.extent} />
        ))}
      </div>
      <div className="viz-caption">
        {viz.count > k ? `First ${k} of ${viz.count} units.` : `All ${viz.count} units.`}{' '}
        {viz.dead ? `${viz.dead} ${viz.dead === 1 ? 'is' : 'are'} zero everywhere ("dead"): ${viz.dead === 1 ? 'it' : 'they'} can't help. ` : ''}
        Each square is scaled on its own. The white ring is your example.
      </div>
    </div>
  )
}

// ---------------------------------------------------------------- sequences [positions, numbers]
function GridView({ viz, width, height, onRow }: { viz: GridViz; width: number; height: number; onRow?: (r: number | null) => void }) {
  const paint = useMemo<Painter>(() => {
    const q = int8(viz)
    return (px) => {
      for (let i = 0; i < viz.rows * viz.cols; i++) put(px, i * 4, q[i])
    }
  }, [viz])
  const [cw, ch] = fit(viz.cols, viz.rows, width, height)
  return (
    <Pixels
      w={viz.cols}
      h={viz.rows}
      cssW={cw}
      cssH={ch}
      paint={paint}
      onMove={onRow && ((_, y) => onRow(y))}
      onLeave={onRow && (() => onRow(null))}
    />
  )
}

// ---------------------------------------------------------------- flat vectors
function Bars({ viz, width, height }: { viz: VectorViz; width: number; height: number }) {
  const q = int8(viz)
  const n = viz.shown
  const bw = width / n
  const mid = height / 2
  return (
    <svg width={width} height={height} className="bars">
      <line x1={0} x2={width} y1={mid} y2={mid} className="bars-axis" />
      {Array.from(q.slice(0, n)).map((v, i) => {
        const t = v / 127
        const len = Math.abs(t) * (mid - 1)
        return (
          <rect
            key={i}
            x={i * bw + (bw > 3 ? 0.5 : 0)}
            width={Math.max(0.6, bw - (bw > 3 ? 1 : 0))}
            y={t >= 0 ? mid - len : mid}
            height={Math.max(0.5, len)}
            fill={css(divColor(t >= 0 ? 0.85 : -0.85))}
          >
            <title>{`${viz.labels?.[i] ?? `#${i + 1}`}: ${((v / 127) * viz.scale).toFixed(3)}`}</title>
          </rect>
        )
      })}
    </svg>
  )
}

function LabeledBars({ viz }: { viz: VectorViz }) {
  const q = int8(viz)
  return (
    <div className="lbars">
      {viz.labels!.map((name, i) => {
        const t = q[i] / 127
        return (
          <div key={i} className="lbar" title={`${name}: ${(t * viz.scale).toFixed(3)}`}>
            <span className="lbar-name">{name}</span>
            <span className="lbar-track">
              <span
                className="lbar-fill"
                style={{
                  left: t >= 0 ? '50%' : `${50 - Math.abs(t) * 50}%`,
                  width: `${Math.abs(t) * 50}%`,
                  background: css(divColor(t >= 0 ? 0.85 : -0.85)),
                }}
              />
            </span>
            <span className="lbar-val">{(t * viz.scale).toFixed(2)}</span>
          </div>
        )
      })}
    </div>
  )
}

function Strip({ viz, width }: { viz: VectorViz; width: number }) {
  const c = Math.min(32, Math.ceil(Math.sqrt(viz.shown * 2))) // wrap into a wide-ish block
  const rows = Math.ceil(viz.shown / c)
  const paint = useMemo<Painter>(() => {
    const q = int8(viz)
    return (px) => {
      for (let i = 0; i < viz.shown; i++) put(px, i * 4, q[i])
    }
  }, [viz])
  const [cw, ch] = fit(c, rows, width, width)
  return <Pixels w={c} h={rows} cssW={cw} cssH={ch} paint={paint} />
}

function Sparkline({ values, width, height, extra }: { values: number[]; width: number; height: number; extra?: number }) {
  const all = extra !== undefined ? [...values, extra] : values
  const lo = Math.min(...all)
  const hi = Math.max(...all)
  const span = hi - lo || 1
  const n = all.length
  const X = (i: number) => (i / Math.max(1, n - 1)) * (width - 6) + 3
  const Y = (v: number) => height - 3 - ((v - lo) / span) * (height - 6)
  return (
    <svg width={width} height={height} className="spark">
      <polyline points={values.map((v, i) => `${X(i)},${Y(v)}`).join(' ')} />
      {extra !== undefined && <circle cx={X(n - 1)} cy={Y(extra)} r={3} className="spark-target" />}
    </svg>
  )
}

// ---------------------------------------------------------------- raw example image
export function ExampleImage({ ex, size }: { ex: PreviewExample; size: number }) {
  const paint = useMemo<Painter>(() => {
    const b = bytes(ex)
    const ch = ex.channels ?? 1
    return (px, w, h) => {
      for (let i = 0; i < w * h; i++) {
        px[i * 4] = b[i * ch]
        px[i * 4 + 1] = b[i * ch + (ch === 3 ? 1 : 0)]
        px[i * 4 + 2] = b[i * ch + (ch === 3 ? 2 : 0)]
        px[i * 4 + 3] = 255
      }
    }
  }, [ex])
  const [cw, ch] = fit(ex.w ?? 1, ex.h ?? 1, size, size)
  return <Pixels w={ex.w ?? 1} h={ex.h ?? 1} cssW={cw} cssH={ch} paint={paint} />
}

// ---------------------------------------------------------------- attention
function attentionPainter(att: AttentionViz, head: number | 'avg'): Painter {
  const b = bytes(att)
  const T = att.size
  return (px) => {
    const row = new Float32Array(T)
    for (let i = 0; i < T; i++) {
      let max = 0
      for (let j = 0; j < T; j++) {
        let v = 0
        if (head === 'avg') {
          for (let h = 0; h < att.heads; h++) v += b[h * T * T + i * T + j]
          v /= att.heads
        } else v = b[head * T * T + i * T + j]
        row[j] = v
        if (v > max) max = v
      }
      for (let j = 0; j < T; j++) {
        // brightness is relative within each row: "of everything this position looks at, how much goes here?"
        const c = divColor(max ? row[j] / max : 0)
        const o = (i * T + j) * 4
        px[o] = c[0]
        px[o + 1] = c[1]
        px[o + 2] = c[2]
        px[o + 3] = 255
      }
    }
  }
}

export function attentionWeights(att: AttentionViz, head: number | 'avg', i: number): number[] {
  const b = bytes(att)
  const T = att.size
  const out: number[] = []
  for (let j = 0; j < T; j++) {
    let v = 0
    if (head === 'avg') {
      for (let h = 0; h < att.heads; h++) v += b[h * T * T + i * T + j]
      v /= att.heads
    } else v = b[head * T * T + i * T + j]
    out.push(v / 255)
  }
  return out
}

function AttentionThumb({ att }: { att: AttentionViz }) {
  const paint = useMemo(() => attentionPainter(att, 'avg'), [att])
  return <Pixels w={att.size} h={att.size} cssW={44} cssH={44} paint={paint} title="Attention: who looks at whom" />
}

/** A vision transformer: where its class token looks, drawn over the photo. Brighter squares get more attention. */
export function PatchAttention({ map, ex }: { map: PatchMapViz; ex: PreviewExample }) {
  const [head, setHead] = useState<number | 'avg'>('avg')
  const g = map.grid
  const paint = useMemo<Painter>(() => {
    const b = bytes(map)
    const raw = bytes(ex)
    const ch = ex.channels ?? 1
    const ew = ex.w ?? 1
    const eh = ex.h ?? 1
    const cell = new Float32Array(g * g)
    for (let i = 0; i < g * g; i++) {
      if (head === 'avg') {
        let v = 0
        for (let h = 0; h < map.heads; h++) v += b[h * g * g + i]
        cell[i] = v / map.heads
      } else cell[i] = b[head * g * g + i]
    }
    const peak = Math.max(...cell) || 1
    const GLOW: RGB = [255, 150, 60]
    return (px, w, h) => {
      for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++) {
          const e = Math.floor((y * eh) / h) * ew + Math.floor((x * ew) / w)
          let gray = 0
          for (let c = 0; c < ch; c++) gray += raw[e * ch + c]
          gray /= ch * 255
          const a = cell[Math.floor((y * g) / h) * g + Math.floor((x * g) / w)] / peak
          const base: RGB = [gray * 120 + 14, gray * 120 + 16, gray * 120 + 22]
          const c = mix(base, GLOW, a ** 1.5 * 0.9)
          px.set([c[0], c[1], c[2], 255], (y * w + x) * 4)
        }
    }
  }, [map, ex, head, g])
  return (
    <div className="patch-att">
      <Pixels w={g * 8} h={g * 8} cssW={196} cssH={196} paint={paint} title="Where the class token looks" />
      {map.heads > 1 && (
        <div className="segmented small">
          <button className={head === 'avg' ? 'active' : ''} onClick={() => setHead('avg')}>
            all heads
          </button>
          {Array.from({ length: map.heads }, (_, h) => (
            <button key={h} className={head === h ? 'active' : ''} onClick={() => setHead(h)}>
              {h + 1}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

export function AttentionView({ att, tokens }: { att: AttentionViz; tokens?: string[] | null }) {
  const [head, setHead] = useState<number | 'avg'>('avg')
  const [hover, setHover] = useState<{ i: number; j: number } | null>(null)
  const [query, setQuery] = useState<number | null>(null)
  const paint = useMemo(() => attentionPainter(att, head), [att, head])
  const T = att.size
  const last = Math.min(T, tokens?.length ?? T) - 1 // typed text is padded after its last character
  const q = query ?? hover?.i ?? last
  const weights = useMemo(() => attentionWeights(att, head, q), [att, head, q])
  const maxW = Math.max(...weights) || 1
  const label = (k: number) => (tokens ? JSON.stringify(tokens[k] ?? '') : `position ${k + 1}`)

  return (
    <div className="attn">
      <div className="segmented small">
        <button className={head === 'avg' ? 'active' : ''} onClick={() => setHead('avg')}>
          All heads
        </button>
        {Array.from({ length: att.heads }, (_, h) => (
          <button key={h} className={head === h ? 'active' : ''} onClick={() => setHead(h)}>
            {h + 1}
          </button>
        ))}
      </div>
      <div className="attn-matrix">
        <Pixels
          w={T}
          h={T}
          cssW={232}
          cssH={232}
          paint={paint}
          onMove={(x, y) => setHover({ i: Math.min(T - 1, y), j: Math.min(T - 1, x) })}
          onLeave={() => setHover(null)}
        />
        <div className="attn-axis-y">each row: a position →</div>
        <div className="attn-axis-x">← what it looks at</div>
      </div>
      <div className="attn-read">
        {hover ? (
          <>
            {label(hover.i)} gives <b>{Math.round(attentionWeights(att, head, hover.i)[hover.j] * 100)}%</b> of its attention to{' '}
            {label(hover.j)}
          </>
        ) : (
          'Hover the picture to read it.'
        )}
      </div>
      {tokens && (
        <>
          <div className="viz-caption">
            Where {query === null ? 'a character' : label(q)} looks. {query === null ? 'Hover or click a character.' : 'Click it again to let go.'}
          </div>
          <div className="attn-text" onMouseLeave={() => setHover(null)}>
            {tokens.slice(0, T).map((c, j) => {
              const w = j === q ? 0 : weights[j] / maxW
              return (
                <span
                  key={j}
                  className={`attn-ch ${j === q ? 'q' : ''} ${j > q && weights[j] === 0 ? 'future' : ''}`}
                  style={{ background: j === q ? undefined : `rgba(242,107,58,${(w * 0.85).toFixed(3)})` }}
                  onMouseEnter={() => query === null && setHover({ i: j, j })}
                  onClick={() => setQuery(query === j ? null : j)}
                  title={j === q ? 'this character is looking' : `${Math.round(weights[j] * 100)}% of the attention`}
                >
                  {c === '\n' ? '↵' : c}
                </span>
              )
            })}
          </div>
        </>
      )}
    </div>
  )
}

// ---------------------------------------------------------------- predictions
function PredThumb({ pred }: { pred: PreviewPrediction }) {
  if (pred.kind === 'probs') {
    const top = pred.probs.indexOf(Math.max(...pred.probs))
    const shown = pred.probs.length <= 20
    return (
      <div className="pred-thumb">
        {shown && (
          <div className="mini-probs">
            {pred.probs.map((p, i) => (
              <span
                key={i}
                className={i === pred.target ? 'target' : ''}
                style={{ height: `${Math.max(4, p * 100)}%`, opacity: i === top ? 1 : 0.55 }}
              />
            ))}
          </div>
        )}
        <span>
          guess <b>{pred.labels[top]}</b> {Math.round(pred.probs[top] * 100)}%
        </span>
      </div>
    )
  }
  if (pred.kind === 'next')
    return (
      <div className="pred-thumb">
        <span>
          next: <b className="mono">{JSON.stringify(pred.top[0]?.char ?? '')}</b> {Math.round((pred.top[0]?.p ?? 0) * 100)}%
        </span>
      </div>
    )
  if (pred.kind === 'value')
    return (
      <div className="pred-thumb">
        <span>
          says <b>{fmt(pred.predicted[0])}</b> · true {fmt(pred.actual[0])}
        </span>
      </div>
    )
  if (pred.kind === 'own')
    return (
      <div className="pred-thumb">
        <span>
          guess <b>{pred.top[0]?.label}</b> {Math.round((pred.top[0]?.p ?? 0) * 100)}%
        </span>
      </div>
    )
  return <div className="pred-thumb bad">output doesn't fit the data</div>
}

/** A list of plain numbers as a bar picture (each bar scaled by the biggest). */
export function numbersViz(values: number[], labels?: string[]): VectorViz {
  const scale = Math.max(1e-12, ...values.map(Math.abs))
  const q = new Int8Array(values.map((v) => Math.round((v / scale) * 127)))
  let bin = ''
  new Uint8Array(q.buffer).forEach((b) => (bin += String.fromCharCode(b)))
  return { kind: 'vector', count: values.length, shown: values.length, scale, data: btoa(bin), labels }
}

/** Word pieces back into readable text: GPT-2's pieces carry their own spaces; BERT marks the
 * pieces that continue a word with ##. */
export function tokensText(tokens: string[]): string {
  if (!tokens.some((t) => t.startsWith('##') || /^\[[A-Z]+\]$/.test(t))) return tokens.join('')
  return tokens.map((t, i) => (t.startsWith('##') ? t.slice(2) : i ? ' ' + t : t)).join('')
}

/** A token as a label: spaces made visible. */
const showTok = (t: string) => (t === '\n' ? '↵' : t === ' ' ? '␣' : t.replace(/^ /, '·').replace(/\n/g, '↵'))

const fmt = (v: number | undefined) => (v === undefined ? '—' : Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2))

export function PredictionView({ pred, example }: { pred: PreviewPrediction; example?: PreviewExample }) {
  if (pred.kind === 'probs') {
    const order = pred.probs.map((p, i) => [p, i] as const)
    const rows = pred.probs.length > 12 ? [...order].sort((a, b) => b[0] - a[0]).slice(0, 10) : order
    const top = order.reduce((a, b) => (b[0] > a[0] ? b : a))
    return (
      <div className="pred">
        <div className="pred-head">
          The model guesses <b>{pred.labels[top[1]]}</b> ({Math.round(top[0] * 100)}% sure).{' '}
          {pred.target >= 0 ? (
            <>
              The right answer is <b>{pred.labels[pred.target]}</b>.
            </>
          ) : (
            'This is your own sentence, so there is no right answer to compare with.'
          )}
        </div>
        <div className="prob-rows">
          {rows.map(([p, i]) => (
            <div key={i} className={`prob-row ${i === pred.target ? 'target' : ''}`}>
              <span className="prob-name">{pred.labels[i]}</span>
              <span className="prob-track">
                <span className="prob-fill" style={{ width: `${p * 100}%` }} />
                <span className="prob-chance" style={{ left: `${pred.chance * 100}%` }} />
              </span>
              <span className="prob-val">{(p * 100).toFixed(0)}%</span>
            </div>
          ))}
        </div>
        <div className="viz-caption">The thin line is chance: {Math.round(pred.chance * 100)}% if the model picked at random.</div>
      </div>
    )
  }
  if (pred.kind === 'own')
    return (
      <div className="pred">
        <div className="pred-head">
          {pred.model} still answers with its own {pred.count.toLocaleString()} labels. Its best guesses:
        </div>
        <div className="prob-rows">
          {pred.top.map((t) => (
            <div key={t.label} className="prob-row">
              <span className="prob-name">{t.label}</span>
              <span className="prob-track">
                <span className="prob-fill" style={{ width: `${t.p * 100}%` }} />
              </span>
              <span className="prob-val">{(t.p * 100).toFixed(0)}%</span>
            </div>
          ))}
        </div>
        <div className="viz-caption">
          {pred.answer && (
            <>
              The dataset calls this <b>{pred.answer}</b>.{' '}
            </>
          )}
          To have it answer with the dataset's {pred.classes} classes instead, set the last Linear to {pred.classes} units. Only that brick
          starts fresh; everything else keeps what it learned. That is fine-tuning.
        </div>
      </div>
    )
  if (pred.kind === 'next' && pred.guess_tokens) {
    const read = pred.read_tokens ?? []
    const guesses = pred.guess_tokens
    return (
      <div className="pred">
        <div className="viz-caption">After every word piece it read (top), the model guesses the next one (below). Green: it guessed right.</div>
        <div className="tok-pairs">
          {guesses.map((g, i) => (
            <span key={i} className="tok-pair">
              <b>{showTok(read[i] ?? '')}</b>
              <i className={g === pred.target_tokens?.[i] ? 'hit' : ''}>{showTok(g)}</i>
            </span>
          ))}
        </div>
        <div className="pred-head">
          {pred.accuracy !== null && (
            <>
              Right <b>{Math.round(pred.accuracy * 100)}%</b> of the time.{' '}
            </>
          )}
          After the last word piece it would write:
        </div>
        <div className="next-top">
          {pred.top.map((t) => (
            <span key={t.char}>
              <b className="mono">{JSON.stringify(t.char)}</b> {(t.p * 100).toFixed(0)}%
            </span>
          ))}
        </div>
      </div>
    )
  }
  if (pred.kind === 'next') {
    const src = example?.text ?? ''
    return (
      <div className="pred">
        <div className="viz-caption">At every position the model guesses the next character. Text it read, then its guesses:</div>
        <pre className="guess-pair">
          <span className="gl">read </span>
          {src.replace(/\n/g, '↵')}
          {'\n'}
          <span className="gl">next </span>
          <span className="gp">
            {' '}
            {Array.from(pred.guesses).map((g, i) => (
              <span key={i} className={g === pred.target[i] ? 'hit' : ''}>
                {g === '\n' ? '↵' : g}
              </span>
            ))}
          </span>
        </pre>
        <div className="pred-head">
          {pred.accuracy !== null && (
            <>
              Right <b>{Math.round(pred.accuracy * 100)}%</b> of the time (chance is {Math.max(1, Math.round(pred.chance * 100))}%).{' '}
            </>
          )}
          After the last character it would write:
        </div>
        <div className="next-top">
          {pred.top.map((t) => (
            <span key={t.char}>
              <b className="mono">{JSON.stringify(t.char)}</b> {(t.p * 100).toFixed(0)}%
            </span>
          ))}
        </div>
      </div>
    )
  }
  if (pred.kind === 'value')
    return (
      <div className="pred">
        <div className="pred-head">
          The model says <b>{pred.predicted.map(fmt).join(', ')}</b>. The right answer is <b>{pred.actual.map(fmt).join(', ')}</b>.
        </div>
      </div>
    )
  return (
    <div className="callout warn">
      The model gives {pred.got.join(' × ')} numbers here, but the data needs {pred.expected} per answer.
    </div>
  )
}

// ---------------------------------------------------------------- per-brick pictures
function TokensThumb({ tokens }: { tokens: string[] }) {
  const s = tokensText(tokens).replace(/\n/g, '↵')
  return <div className="tok-thumb mono">{s.length > 22 ? s.slice(0, 22) + '…' : s}</div>
}

function TokensView({ tokens, ids }: { tokens: string[]; ids: number[] }) {
  return (
    <div className="tok-cells">
      {tokens.map((c, i) => (
        <span key={i} className="tok-cell" title={`${JSON.stringify(c)} → id ${ids[i]}`}>
          <b>{showTok(c)}</b>
          <i>{ids[i]}</i>
        </span>
      ))}
    </div>
  )
}

export function ExampleThumb({ ex, size = 52 }: { ex: PreviewExample; size?: number }) {
  if (ex.kind === 'image') return <ExampleImage ex={ex} size={size} />
  if (ex.kind === 'series' && ex.values) return <Sparkline values={ex.values} width={Math.round(size * 1.8)} height={Math.round(size * 0.65)} />
  return null
}

/** The small picture next to a brick on the canvas. */
export const Thumb = memo(function Thumb({ node, isInput, example, plane }: {
  node: PreviewNode
  isInput: boolean
  example?: PreviewExample
  plane?: PlaneInfo | null
}) {
  if (node.error) return <div className="thumb bad">{node.error}</div>
  if (node.prediction && plane?.decision)
    return (
      <div className="thumb">
        <PlaneView plane={plane} size={56} every={2} />
        <PredThumb pred={node.prediction} />
      </div>
    )
  if (node.prediction) return <div className="thumb"><PredThumb pred={node.prediction} /></div>
  if (isInput && plane) return <div className="thumb"><PlaneView plane={plane} size={56} decision={false} every={2} /></div>
  if (node.plane)
    return (
      <div className="thumb">
        <MapsView viz={node.plane} max={8} cols={4} width={4 * 26 + 3} maxH={53} smooth />
      </div>
    )
  if (isInput && example?.kind === 'image') return <div className="thumb"><ExampleImage ex={example} size={52} /></div>
  const v = node.viz
  if (!v) return null
  return (
    <div className="thumb">
      <VizBody viz={v} size="thumb" />
      {node.attention && <AttentionThumb att={node.attention} />}
    </div>
  )
})

function VizBody({ viz, size }: { viz: Viz; size: 'thumb' | 'large' }) {
  const big = size === 'large'
  switch (viz.kind) {
    case 'maps':
      return big ? (
        <MapsView viz={viz} max={8} cols={4} width={viz.shown <= 2 ? 150 : 268} />
      ) : (
        <MapsView viz={viz} max={viz.shown >= 8 ? 8 : 4} cols={4} width={viz.shown === 1 ? 52 : 100} maxH={56} />
      )
    case 'grid':
      return <GridView viz={viz} width={big ? 268 : 96} height={big ? 140 : 60} />
    case 'vector':
      if (big && viz.labels) return <LabeledBars viz={viz} />
      if (viz.shown <= (big ? 64 : 32)) return <Bars viz={viz} width={big ? 268 : 96} height={big ? 80 : 36} />
      return <Strip viz={viz} width={big ? 256 : 60} />
    case 'series':
      return <Sparkline values={viz.values} width={big ? 268 : 92} height={big ? 80 : 34} />
    case 'tokens':
      return big ? <TokensView tokens={viz.tokens} ids={viz.ids} /> : <TokensThumb tokens={viz.tokens} />
  }
}

/** Caption saying how much of the tensor the picture shows. */
function vizNote(viz: Viz): string | null {
  if (viz.kind === 'maps') {
    const k = Math.min(8, viz.shown)
    return viz.count > k ? `First ${k} of ${viz.count} maps` : viz.count > 1 ? `All ${viz.count} maps` : null
  }
  if (viz.kind === 'grid') {
    const r = viz.rows < viz.rows_total ? `first ${viz.rows} of ${viz.rows_total}` : `${viz.rows}`
    const c = viz.cols < viz.cols_total ? `first ${viz.cols} of ${viz.cols_total}` : `${viz.cols}`
    const pieces = viz.row_labels?.some((t) => t.length > 1)
    return `Rows: ${r} positions (${viz.row_labels ? (pieces ? 'word pieces' : 'characters') : 'top to bottom'}). Columns: ${c} numbers.`
  }
  if (viz.kind === 'vector' && viz.shown < viz.count) return `First ${viz.shown.toLocaleString()} of ${viz.count.toLocaleString()} numbers`
  if (viz.kind === 'tokens')
    return viz.tokens.some((t) => t.length > 1)
      ? "The text is split into word pieces (common words whole, rare ones in parts), and each piece becomes its id number in the model's list of pieces. Those numbers are all the model actually reads."
      : 'Each character becomes its id number, the only thing the model actually reads.'
  return null
}

export function statsLine(s: TensorStats | undefined): string | null {
  if (!s) return null
  const zeros = s.zeros >= 0.01 ? ` · ${Math.round(s.zeros * 100)}% exactly zero` : ''
  return `Values from ${s.min.toFixed(2)} to ${s.max.toFixed(2)}${zeros}`
}

/** The bigger picture in the Inspector. */
export function LargeViz({ node, note: withNote = true }: { node: PreviewNode; note?: boolean }) {
  if (node.error) return <div className="callout error">{node.error}</div>
  const v = node.viz
  if (!v) return null
  const note = withNote ? vizNote(v) : null
  return (
    <div className="viz-large">
      <VizBody viz={v} size="large" />
      {note && <div className="viz-caption">{note}</div>}
    </div>
  )
}

// ---------------------------------------------------------------- activation curves
/** What an activation does to any number (the curve), with this example's numbers as dots on it, and
 * below it the slope: on the way back, the push is multiplied by it. */
export function CurveView({ c }: { c: CurveViz }) {
  const W = 268
  const H = 128
  const SH = 42
  const n = c.y.length
  const xAt = (i: number) => c.x0 + ((c.x1 - c.x0) * i) / (n - 1)
  const yLo = Math.min(0, ...c.y)
  const yHi = Math.max(0.5, ...c.y)
  const sLo = Math.min(0, ...c.slope)
  const sHi = Math.max(1, ...c.slope)
  const X = (x: number) => 6 + ((x - c.x0) / (c.x1 - c.x0 || 1)) * (W - 12)
  const Y = (y: number) => H - 6 - ((y - yLo) / (yHi - yLo || 1)) * (H - 12)
  const SY = (s: number) => SH - 4 - ((s - sLo) / (sHi - sLo || 1)) * (SH - 8)
  const f = (x: number) => {
    const t = ((x - c.x0) / (c.x1 - c.x0 || 1)) * (n - 1)
    const i = Math.max(0, Math.min(n - 2, Math.floor(t)))
    return c.y[i] + (c.y[i + 1] - c.y[i]) * (t - i)
  }
  const line = (vals: number[], toY: (v: number) => number) => vals.map((v, i) => `${X(xAt(i)).toFixed(1)},${toY(v).toFixed(1)}`).join(' ')
  return (
    <div className="curve">
      <svg width={W} height={H} className="curve-svg">
        <line x1={X(0)} x2={X(0)} y1={4} y2={H - 4} className="axis" />
        <line x1={4} x2={W - 4} y1={Y(0)} y2={Y(0)} className="axis" />
        <polyline points={line(c.y, Y)} className="fn" />
        {c.inputs.map((v, i) => (
          <circle key={i} cx={X(v)} cy={Y(f(v))} r={2.4} className="dot" />
        ))}
        <text x={6} y={H - 2} className="lbl">{c.x0}</text>
        <text x={W - 6} y={H - 2} className="lbl end">{c.x1}</text>
        <text x={X(0) + 4} y={10} className="lbl">{yHi.toFixed(1)}</text>
      </svg>
      <svg width={W} height={SH} className="curve-svg slope">
        <line x1={4} x2={W - 4} y1={SY(0)} y2={SY(0)} className="axis" />
        <polyline points={line(c.slope, SY)} className="sl" />
        <text x={6} y={10} className="lbl">slope</text>
        <text x={W - 6} y={10} className="lbl end">{sHi.toFixed(2)}</text>
      </svg>
    </div>
  )
}

// ---------------------------------------------------------------- why this guess
const tint = (v: number, a = 1) => {
  const c = divColor(v)
  return `rgba(${c.map(Math.round).join(',')},${(Math.min(1, Math.abs(v)) ** 0.8 * a).toFixed(2)})`
}

/** The example with the parts that pushed the guess highlighted: orange toward it, blue against it. */
export function WhyView({ why, example }: { why: WhyViz; example?: PreviewExample }) {
  if (why.kind === 'pixels') {
    const img = example?.kind === 'image' && example.h === why.h && example.w === why.w ? example : null
    return <WhyPixels why={why} img={img} />
  }
  if (why.kind === 'tokens') {
    const chars = why.tokens ?? Array.from(example?.text ?? '')
    const pieces = !!why.tokens
    return (
      <pre className={`why-text ${pieces ? 'pieces' : ''}`}>
        {chars.slice(0, why.values.length).map((c, i) => (
          <span key={i} style={{ background: tint(why.values[i], 0.85) }} title={`${Math.round(why.values[i] * 100)}`}>
            {pieces ? showTok(c) : c === '\n' ? '↵' : c}
          </span>
        ))}
        {why.task === 'next_token' && <b className="why-next">{why.target === '\n' ? '↵' : why.target}</b>}
      </pre>
    )
  }
  if (why.kind === 'fields')
    return (
      <div className="why-fields">
        {why.names.map((n, i) => (
          <div key={n} className="why-field">
            <span className="why-name">{n}</span>
            <span className="why-track">
              <span
                className="why-bar"
                style={{
                  background: tint(why.values[i] >= 0 ? 0.9 : -0.9),
                  left: why.values[i] >= 0 ? '50%' : `${50 + why.values[i] * 50}%`,
                  width: `${Math.abs(why.values[i]) * 50}%`,
                }}
              />
            </span>
          </div>
        ))}
      </div>
    )
  const vals = example?.values ?? []
  const W = 268
  const H = 70
  const lo = Math.min(...vals)
  const hi = Math.max(...vals)
  const n = why.values.length
  const X = (i: number) => 4 + (i / Math.max(1, n - 1)) * (W - 8)
  const Y = (v: number) => H - 6 - ((v - lo) / (hi - lo || 1)) * (H - 12)
  return (
    <svg width={W} height={H} className="spark">
      {why.values.map((v, i) => (
        <rect key={i} x={X(i) - (W - 8) / n / 2} y={0} width={(W - 8) / n} height={H} fill={tint(v, 0.7)} />
      ))}
      {vals.length === n && <polyline points={vals.map((v, i) => `${X(i)},${Y(v)}`).join(' ')} />}
    </svg>
  )
}

export function WhyPixels({ why, img, size = 180 }: { why: { h: number; w: number; scale: number; data: string }; img: PreviewExample | null; size?: number }) {
  const paint = useMemo<Painter>(() => {
    const q = int8(why)
    const raw = img ? bytes(img) : null
    const ch = img?.channels ?? 1
    // the example in soft gray on dark, so the pushes (orange toward the guess, blue against) stand out
    const TOWARD: RGB = [255, 150, 60]
    const AGAINST: RGB = [80, 150, 255]
    return (px) => {
      for (let i = 0; i < why.h * why.w; i++) {
        let g = 0.5
        if (raw) {
          let sum = 0
          for (let c = 0; c < ch; c++) sum += raw[i * ch + c]
          g = sum / ch / 255
        }
        const base: RGB = [g * 95 + 16, g * 95 + 18, g * 95 + 24]
        const v = q[i] / 127
        const a = Math.min(1, Math.abs(v) * 3) ** 0.6
        const c = mix(base, v >= 0 ? TOWARD : AGAINST, a * 0.92)
        px.set([c[0], c[1], c[2], 255], i * 4)
      }
    }
  }, [why, img])
  const [cw, ch] = fit(why.w, why.h, size, size)
  return <Pixels w={why.w} h={why.h} cssW={cw} cssH={ch} paint={paint} />
}

// ---------------------------------------------------------------- what a brick learned
/** A brick's filters (or per-pixel weights) as little pictures, each scaled on its own. */
export function FiltersView({ viz }: { viz: FiltersViz }) {
  const k = viz.shown
  const cols = viz.h * viz.w <= 16 ? 8 : k <= 9 ? 3 : 4
  const size = Math.max(viz.h, viz.w) <= 5 ? 26 : cols >= 4 ? 60 : 80
  const paint = useMemo(() => {
    const b = bytes(viz)
    const q = new Int8Array(b.buffer)
    const n = viz.h * viz.w
    return (m: number): Painter =>
      (px) => {
        for (let i = 0; i < n; i++) {
          if (viz.channels === 3) {
            const o = (m * n + i) * 3
            px.set([b[o], b[o + 1], b[o + 2], 255], i * 4)
          } else put(px, i * 4, q[m * n + i])
        }
      }
  }, [viz])
  return (
    <div className="filters" style={{ gridTemplateColumns: `repeat(${cols}, ${size}px)` }}>
      {Array.from({ length: k }, (_, m) => (
        <Pixels key={m} w={viz.w} h={viz.h} cssW={size} cssH={Math.round((size * viz.h) / viz.w)} paint={paint(m)} title={`Filter ${m + 1}`} />
      ))}
    </div>
  )
}

const charKind = (c: string) =>
  /[aeiou]/i.test(c) ? 0 : /[a-z]/i.test(c) ? (c === c.toUpperCase() ? 2 : 1) : /[0-9]/.test(c) ? 3 : /\s/.test(c) ? 4 : 5
const CHAR_KINDS: [string, string][] = [
  ['vowels', '#f2994a'],
  ['consonants', '#5b8def'],
  ['capitals', '#a77bff'],
  ['digits', '#45c486'],
  ['space, new line', '#e2e8f0'],
  ['punctuation', '#ee6aa7'],
]

/** Word pieces by kind. BERT-style pieces mark the parts that continue a word with ##; GPT-2-style
 * pieces that start a word carry the space before it. */
const pieceKind = (bert: boolean) => (t: string) =>
  /^\[[A-Z]+\]$/.test(t) || /^\s+$/.test(t)
    ? 4
    : /^(##| )?\d/.test(t)
      ? 3
      : bert
        ? t.startsWith('##') ? 1 : /^[A-Za-z]/.test(t) ? 0 : 5
        : /^ ?[A-Za-z]/.test(t) ? (t.startsWith(' ') || /^[A-Z]/.test(t) ? 0 : 1) : 5
const PIECE_KINDS: [string, string][] = [
  ['words', '#f2994a'],
  ['parts of words', '#5b8def'],
  ['', ''],
  ['numbers', '#45c486'],
  ['spaces, markers', '#e2e8f0'],
  ['punctuation', '#ee6aa7'],
]

/** Every character (or common word piece) as a point: the model places tokens it treats alike close together. */
export function EmbeddingMap({ viz, size = 260 }: { viz: EmbeddingViz; size?: number }) {
  const pad = 12
  const X = (v: number) => pad + ((v + 1) / 2) * (size - 2 * pad)
  const Y = (v: number) => pad + ((1 - v) / 2) * (size - 2 * pad)
  const pieces = viz.tokens.some((t) => t.length > 1)
  const kindOf = pieces ? pieceKind(viz.tokens.some((t) => t.startsWith('##') || /^\[[A-Z]+\]$/.test(t))) : charKind
  const KINDS = pieces ? PIECE_KINDS : CHAR_KINDS
  const present = new Set<number>(viz.tokens.map(kindOf))
  return (
    <div className="emb-map">
      <svg width={size} height={size} className="emb-svg">
        {viz.tokens.map((t, i) => (
          <text key={i} x={X(viz.points[i][0])} y={Y(viz.points[i][1])} fill={KINDS[kindOf(t)][1]} className={pieces ? 'piece' : ''}>
            {pieces ? showTok(t).replace(/^·/, '') : t === ' ' ? '␣' : t === '\n' ? '↵' : t}
          </text>
        ))}
      </svg>
      <div className="legend">
        {KINDS.map(([name, color], k) =>
          present.has(k) && name ? (
            <span key={name}>
              <i className="dot" style={{ background: color }} /> {name}
            </span>
          ) : null,
        )}
      </div>
    </div>
  )
}

export function Legend() {
  return (
    <div className="legend">
      <span>
        <i style={{ background: css(divColor(-0.9)) }} /> negative
      </span>
      <span>
        <i style={{ background: css(ZERO), outline: '1px solid #333a49' }} /> zero
      </span>
      <span>
        <i style={{ background: css(divColor(0.9)) }} /> positive
      </span>
    </div>
  )
}
