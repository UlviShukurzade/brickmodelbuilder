import { create } from 'zustand'
import type { Connection, Edge, Node, NodeChangeset, EdgeChangeset } from '@xyflow/react'
import { addEdge } from '@xyflow/react'
import {
  api,
  type Analysis,
  type Backprop,
  type BrickSpec,
  type Catalog,
  type DatasetConfig,
  type DatasetInfo,
  type Graph,
  type Preview,
  type PreviewOptions,
  type Project,
  type SystemInfo,
  type TrainConfig,
} from './api'

/** `pretrained`: the downloaded model this brick starts from (see GraphNode). */
export type BrickData = { brick: string; params: Record<string, unknown>; pretrained?: string }
export type BrickNode = Node<BrickData, 'brick'>

export type Tab = 'build' | 'train' | 'deploy'
export type LearnSpeed = 'slow' | 'normal' | 'fast'

/** One learning step, slowly: 0 forward, 1 the error, 2 the way back (sub = how far back), 3 the nudge, 4 the step. */
export type StepMode = { stage: number; sub: number; data: Backprop | null; lr: number; busy: boolean; error?: string }

type Snapshot = { nodes: BrickNode[]; edges: Edge[] }

type State = {
  system: SystemInfo | null
  catalog: Catalog | null
  specs: Record<string, BrickSpec>
  project: Project | null
  nodes: BrickNode[]
  edges: Edge[]
  analysis: Analysis | null
  datasetInfo: DatasetInfo | null
  tab: Tab
  saving: 'idle' | 'saving' | 'saved' | 'error'
  toast: { msg: string; kind: 'info' | 'error' | 'success' } | null
  past: Snapshot[]
  future: Snapshot[]
  // live preview: one example flowing through the (untrained) model
  previewOn: boolean
  preview: Preview | null
  previewOpts: PreviewOptions
  previewState: { status: 'idle' | 'loading' | 'error' | 'download'; message?: string }
  // watch it learn: the model trains right in the editor while the pictures update
  liveSession: string
  learning: boolean
  learnSpeed: LearnSpeed
  maxTimes: number | null // at Max: how many times faster than 1× the current model really learns (measured)
  race: { graph: Graph; at: number } | null // a pinned copy of the model ("A") that learns alongside it
  stepMode: StepMode | null

  init: () => Promise<void>
  openProject: (id: string) => Promise<void>
  setTab: (t: Tab) => void
  notify: (msg: string, kind?: 'info' | 'error' | 'success') => void

  onNodesChange: (c: NodeChangeset<BrickNode>) => void
  onEdgesChange: (c: EdgeChangeset<Edge>) => void
  onConnect: (c: Connection) => void
  checkpoint: () => void
  undo: () => void
  redo: () => void
  addBrick: (type: string, position?: { x: number; y: number }, after?: string | null) => string
  updateParams: (id: string, params: Record<string, unknown>) => void
  startFresh: (id: string) => void
  deleteNodes: (ids: string[]) => void
  setGraph: (g: Graph) => void
  autoLayout: () => void

  setProjectName: (name: string) => void
  setDataset: (cfg: DatasetConfig | null) => Promise<void>
  setTraining: (patch: Partial<TrainConfig>) => void
  graph: () => Graph
  setPreviewOn: (on: boolean) => void
  setPreviewOpts: (patch: Partial<PreviewOptions>) => void
  setLearning: (on: boolean) => void
  setLearnSpeed: (s: LearnSpeed) => void
  setRace: (on: boolean) => void
  startStep: () => Promise<void>
  goStep: (stage: number, sub?: number) => Promise<void>
  setStepLr: (lr: number) => Promise<void>
  exitStep: () => void
}

function storedPreviewOn(): boolean {
  try {
    return localStorage.getItem('brick:preview') !== 'off'
  } catch {
    return true
  }
}

const freshPreview = {
  preview: null,
  previewOpts: { index: 0, seed: 0, text: null },
  previewState: { status: 'idle' as const },
  learning: false,
  race: null,
  maxTimes: null,
  stepMode: null,
}

const sessionId = () => (crypto.randomUUID?.() ?? `s${Date.now().toString(36)}${Math.random().toString(36).slice(2)}`)

let uid = 0
let lastEdit = { id: '', t: 0 }
const newId = () => `b${Date.now().toString(36)}${(uid++).toString(36)}`

export function toFlow(g: Graph): { nodes: BrickNode[]; edges: Edge[] } {
  return {
    nodes: g.nodes.map((n) => ({
      id: n.id,
      type: 'brick',
      position: n.position ?? { x: 0, y: 0 },
      data: n.pretrained ? { brick: n.type, params: n.params ?? {}, pretrained: n.pretrained } : { brick: n.type, params: n.params ?? {} },
    })),
    edges: g.edges.map((e, i) => ({ id: e.id ?? `e${i}-${e.source}-${e.target}`, source: e.source, target: e.target })),
  }
}

export function fromFlow(nodes: BrickNode[], edges: Edge[]): Graph {
  return {
    nodes: nodes.map((n) => ({
      id: n.id,
      type: n.data.brick,
      params: n.data.params,
      position: { x: Math.round(n.position.x), y: Math.round(n.position.y) },
      ...(n.data.pretrained ? { pretrained: n.data.pretrained } : {}),
    })),
    edges: edges.map((e) => ({ id: e.id, source: e.source, target: e.target })),
  }
}

function defaults(spec: BrickSpec | undefined): Record<string, unknown> {
  const p: Record<string, unknown> = {}
  spec?.params.forEach((x) => (p[x.name] = x.default))
  return p
}

export const useStore = create<State>((set, get) => ({
  system: null,
  catalog: null,
  specs: {},
  project: null,
  nodes: [],
  edges: [],
  analysis: null,
  datasetInfo: null,
  tab: 'build',
  saving: 'idle',
  toast: null,
  past: [],
  future: [],
  previewOn: storedPreviewOn(),
  ...freshPreview,
  liveSession: sessionId(),
  learnSpeed: 'normal',

  init: async () => {
    const [system, catalog] = await Promise.all([api.system(), api.catalog()])
    const specs: Record<string, BrickSpec> = {}
    catalog.bricks.forEach((b) => (specs[b.type] = b))
    set({ system, catalog, specs })
  },

  openProject: async (id) => {
    const project = await api.project(id)
    const { nodes, edges } = toFlow(project.graph)
    set({ project, nodes, edges, analysis: null, past: [], future: [], datasetInfo: null, tab: 'build', ...freshPreview })
    try {
      localStorage.setItem('brick:lastProject', id)
    } catch {
      /* storage unavailable */
    }
    if (project.dataset?.id) {
      api.describe(project.dataset).then((info) => set({ datasetInfo: info })).catch(() => {})
    }
  },

  setTab: (tab) => set({ tab }),

  notify: (msg, kind = 'info') => {
    set({ toast: { msg, kind } })
    const current = get().toast
    setTimeout(() => {
      if (get().toast === current) set({ toast: null })
    }, kind === 'error' ? 6000 : 3000)
  },

  onNodesChange: (changes) => {
    const arr = changes.toArray()
    if (arr.some((c) => c.type === 'remove')) get().checkpoint()
    set({ nodes: changes.applyTo(get().nodes) })
  },
  onEdgesChange: (changes) => {
    const arr = changes.toArray()
    if (arr.some((c) => c.type === 'remove')) get().checkpoint()
    set({ edges: changes.applyTo(get().edges) })
  },
  onConnect: (c) => {
    get().checkpoint()
    set({ edges: addEdge({ ...c, id: `e-${newId()}` }, get().edges) })
  },

  checkpoint: () => {
    const { nodes, edges, past } = get()
    set({ past: [...past.slice(-60), { nodes, edges }], future: [] })
  },
  undo: () => {
    const { past, future, nodes, edges } = get()
    const prev = past[past.length - 1]
    if (!prev) return
    set({ nodes: prev.nodes, edges: prev.edges, past: past.slice(0, -1), future: [{ nodes, edges }, ...future] })
  },
  redo: () => {
    const { past, future, nodes, edges } = get()
    const next = future[0]
    if (!next) return
    set({ nodes: next.nodes, edges: next.edges, past: [...past, { nodes, edges }], future: future.slice(1) })
  },

  addBrick: (type, position, after) => {
    const { nodes, edges, specs } = get()
    get().checkpoint()
    const id = newId()
    const anchor = after ? nodes.find((n) => n.id === after) : null
    let pos = position
    let newEdges = edges
    if (!pos && anchor) {
      // insert right after the selected brick: anchor -> new -> anchor's old targets
      pos = { x: anchor.position.x, y: anchor.position.y + 96 }
      const outs = edges.filter((e) => e.source === anchor.id)
      newEdges = [
        ...edges.filter((e) => e.source !== anchor.id),
        { id: `e-${newId()}`, source: anchor.id, target: id },
        ...outs.map((e) => ({ ...e, id: `e-${newId()}`, source: id })),
      ]
      // push everything below down to make room
      const shifted = nodes.map((n) =>
        n.position.y > anchor.position.y + 10 ? { ...n, position: { ...n.position, y: n.position.y + 96 } } : n,
      )
      set({ nodes: shifted })
    }
    if (!pos) {
      const maxY = Math.max(0, ...nodes.map((n) => n.position.y))
      pos = { x: 0, y: maxY + 96 }
    }
    const node: BrickNode = {
      id,
      type: 'brick',
      position: pos,
      data: { brick: type, params: defaults(specs[type]) },
      selected: true,
    }
    set({
      nodes: [...get().nodes.map((n) => ({ ...n, selected: false })), node],
      edges: newEdges,
    })
    return id
  },

  updateParams: (id, params) => {
    // coalesce rapid edits of the same brick (typing, steppers) into one undo step
    const now = Date.now()
    if (lastEdit.id !== id || now - lastEdit.t > 1000) get().checkpoint()
    lastEdit = { id, t: now }
    set({
      nodes: get().nodes.map((n) => (n.id === id ? { ...n, data: { ...n.data, params: { ...n.data.params, ...params } } } : n)),
    })
  },

  startFresh: (id) => {
    get().checkpoint()
    set({
      nodes: get().nodes.map((n) => {
        if (n.id !== id) return n
        const { pretrained: _drop, ...data } = n.data // eslint-disable-line @typescript-eslint/no-unused-vars
        return { ...n, data }
      }),
    })
  },

  deleteNodes: (ids) => {
    get().checkpoint()
    const del = new Set(ids)
    const { nodes, edges } = get()
    // reconnect around a deleted brick that sat in a simple chain
    let kept = edges.filter((e) => !del.has(e.source) && !del.has(e.target))
    for (const id of ids) {
      const ins = edges.filter((e) => e.target === id && !del.has(e.source))
      const outs = edges.filter((e) => e.source === id && !del.has(e.target))
      if (ins.length === 1 && outs.length >= 1) {
        for (const o of outs) {
          if (!kept.some((e) => e.source === ins[0].source && e.target === o.target))
            kept = [...kept, { id: `e-${newId()}`, source: ins[0].source, target: o.target }]
        }
      }
    }
    set({ nodes: nodes.filter((n) => !del.has(n.id)), edges: kept })
  },

  setGraph: (g) => {
    get().checkpoint()
    set(toFlow(g))
  },

  autoLayout: () => {
    get().checkpoint()
    const { nodes, edges } = get()
    const depth: Record<string, number> = {}
    const incoming: Record<string, string[]> = {}
    nodes.forEach((n) => (incoming[n.id] = []))
    edges.forEach((e) => incoming[e.target]?.push(e.source))
    const visit = (id: string, seen: Set<string>): number => {
      if (depth[id] !== undefined) return depth[id]
      if (seen.has(id)) return 0
      seen.add(id)
      const d = Math.max(-1, ...incoming[id].map((s) => visit(s, seen))) + 1
      depth[id] = d
      return d
    }
    nodes.forEach((n) => visit(n.id, new Set()))
    const layers: Record<number, BrickNode[]> = {}
    nodes.forEach((n) => (layers[depth[n.id]] ||= []).push(n))
    const pos: Record<string, { x: number; y: number }> = {}
    Object.entries(layers).forEach(([d, ns]) => {
      ns.sort((a, b) => a.position.x - b.position.x)
      ns.forEach((n, i) => (pos[n.id] = { x: (i - (ns.length - 1) / 2) * 240, y: Number(d) * 96 }))
    })
    set({ nodes: nodes.map((n) => ({ ...n, position: pos[n.id] })) })
  },

  setProjectName: (name) => {
    const p = get().project
    if (p) set({ project: { ...p, name } })
  },

  setDataset: async (cfg) => {
    const p = get().project
    if (!p) return
    // a downloaded model keeps needing its picture size and colors, or its word pieces, whatever the data
    if (cfg && p.dataset) {
      const keep: Partial<DatasetConfig> = {}
      if (p.dataset.prepare && cfg.prepare === undefined) keep.prepare = p.dataset.prepare
      if (p.dataset.tokenizer && cfg.tokenizer === undefined) keep.tokenizer = p.dataset.tokenizer
      cfg = { ...cfg, ...keep }
    }
    const sameData = p.dataset?.id === cfg?.id
    set({ project: { ...p, dataset: cfg }, ...(sameData ? {} : freshPreview) })
    if (!cfg) {
      set({ datasetInfo: null })
      return
    }
    try {
      const info = await api.describe(cfg)
      set({ datasetInfo: info })
      // the Input brick always mirrors the dataset, and so does the vocabulary of a text model
      const vocab = info.vocab_size
      if (vocab && get().nodes.some((n) => n.data.brick === 'Embedding' && n.data.params.num_embeddings !== vocab)) {
        set({
          nodes: get().nodes.map((n) =>
            n.data.brick === 'Embedding' ? { ...n, data: { ...n.data, params: { ...n.data.params, num_embeddings: vocab } } } : n,
          ),
        })
      }
      const inp = get().nodes.find((n) => n.data.brick === 'Input')
      if (inp) {
        const same =
          JSON.stringify(inp.data.params.shape) === JSON.stringify(info.input_shape) && inp.data.params.dtype === info.input_dtype
        if (!same) {
          set({
            nodes: get().nodes.map((n) =>
              n.id === inp.id ? { ...n, data: { ...n.data, params: { shape: info.input_shape, dtype: info.input_dtype } } } : n,
            ),
          })
        }
      }
    } catch (e) {
      get().notify((e as Error).message, 'error')
    }
  },

  setTraining: (patch) => {
    const p = get().project
    if (p) set({ project: { ...p, training: { ...p.training, ...patch } } })
  },

  graph: () => fromFlow(get().nodes, get().edges),

  setPreviewOn: (on) => {
    set({ previewOn: on })
    try {
      localStorage.setItem('brick:preview', on ? 'on' : 'off')
    } catch {
      /* storage unavailable */
    }
  },
  setPreviewOpts: (patch) => set({ previewOpts: { ...get().previewOpts, ...patch } }),
  setLearning: (on) => set({ learning: on }),
  setLearnSpeed: (learnSpeed) => set({ learnSpeed }),
  setRace: (on) => set({ race: on ? { graph: get().graph(), at: Date.now() } : null }),

  startStep: async () => {
    const lr = get().stepMode?.lr ?? 0.03
    set({ learning: false, stepMode: { stage: 0, sub: 0, data: null, lr, busy: true } })
    await fetchStep(false)
  },
  goStep: async (stage, sub = 0) => {
    const m = get().stepMode
    if (!m) return
    set({ stepMode: { ...m, stage, sub } })
    if (stage === 4 && !(m.data?.can && m.data.applied)) await fetchStep(true)
  },
  setStepLr: async (lr) => {
    const m = get().stepMode
    if (!m) return
    set({ stepMode: { ...m, lr } })
    if (m.stage < 4) await fetchStep(false)
  },
  exitStep: () => set({ stepMode: null }),
}))

/** Ask for the backward pass on the example being looked at (and, with `apply`, take the step). */
async function fetchStep(apply: boolean) {
  const s = useStore.getState()
  const m = s.stepMode
  const dataset = s.project?.dataset
  if (!m || !dataset?.id) return
  useStore.setState({ stepMode: { ...m, busy: true, error: undefined } })
  try {
    const data = await api.backprop(s.liveSession, s.graph(), dataset, s.previewOpts, s.project?.training, m.lr, apply)
    const now = useStore.getState().stepMode
    if (!now) return
    useStore.setState({ stepMode: { ...now, data, busy: false } })
    if (data.can && data.applied && data.preview) useStore.setState({ preview: data.preview })
  } catch (e) {
    const now = useStore.getState().stepMode
    if (now) useStore.setState({ stepMode: { ...now, busy: false, error: (e as Error).message } })
  }
}

/** What changed between two versions of a model, in a few plain words. */
export function graphDiff(a: Graph, b: Graph, specs: Record<string, BrickSpec>): string[] {
  const label = (t: string) => specs[t]?.label ?? t
  const an = new Map(a.nodes.map((n) => [n.id, n]))
  const bn = new Map(b.nodes.map((n) => [n.id, n]))
  const counted = (verb: string, types: string[]) => {
    const n: Record<string, number> = {}
    types.forEach((t) => (n[t] = (n[t] ?? 0) + 1))
    return Object.entries(n).map(([t, k]) => `${verb} ${k > 1 ? `${k} ${label(t)}s` : label(t)}`)
  }
  const out = [
    ...counted('removed', [...an.values()].filter((n) => !bn.has(n.id)).map((n) => n.type)),
    ...counted('added', [...bn.values()].filter((n) => !an.has(n.id)).map((n) => n.type)),
  ]
  const val = (v: unknown) => (Array.isArray(v) ? v.join('×') : String(v))
  for (const [id, n] of bn) {
    const o = an.get(id)
    if (!o) continue
    for (const k of new Set([...Object.keys(o.params ?? {}), ...Object.keys(n.params ?? {})])) {
      const x = o.params?.[k]
      const y = n.params?.[k]
      if (JSON.stringify(x) === JSON.stringify(y) || x === undefined || y === undefined) continue
      const pl = specs[n.type]?.params.find((p) => p.name === k)?.label ?? k
      out.push(`${label(n.type)} ${pl.toLowerCase()} ${val(x)} → ${val(y)}`)
    }
  }
  // a connection only counts as rewiring if it isn't just a bridge over a removed brick (or through an added one)
  const reach = (g: Graph, from: string, to: string, through: (id: string) => boolean) => {
    const next = (id: string) => g.edges.filter((e) => e.source === id).map((e) => e.target)
    const stack = next(from)
    const seen = new Set<string>()
    while (stack.length) {
      const id = stack.pop()!
      if (id === to) return true
      if (seen.has(id) || !through(id)) continue
      seen.add(id)
      stack.push(...next(id))
    }
    return false
  }
  const shared = (e: { source: string; target: string }) => an.has(e.source) && an.has(e.target) && bn.has(e.source) && bn.has(e.target)
  const has = (g: Graph, e: { source: string; target: string }) => g.edges.some((x) => x.source === e.source && x.target === e.target)
  const rewired =
    b.edges.some((e) => shared(e) && !has(a, e) && !reach(a, e.source, e.target, (id) => !bn.has(id))) ||
    a.edges.some((e) => shared(e) && !has(b, e) && !reach(b, e.source, e.target, (id) => !an.has(id)))
  if (rewired) out.push('rewired')
  return out
}

// ---------------------------------------------------------------- helpers

/** Find the Linear brick feeding the Output (directly or through activations/dropout). */
export function outputLinear(nodes: BrickNode[], edges: Edge[]): BrickNode | null {
  const out = nodes.find((n) => n.data.brick === 'Output')
  if (!out) return null
  let cur: string | undefined = edges.find((e) => e.target === out.id)?.source
  const passthrough = new Set(['Dropout', 'Softmax', 'Sigmoid', 'ReLU', 'GELU', 'Tanh', 'SiLU', 'LeakyReLU'])
  for (let i = 0; i < 6 && cur; i++) {
    const n = nodes.find((x) => x.id === cur)
    if (!n) return null
    if (n.data.brick === 'Linear') return n
    if (!passthrough.has(n.data.brick)) return null
    const c: string = cur
    cur = edges.find((e) => e.target === c)?.source
  }
  return null
}

export const CATEGORY_COLORS: Record<string, string> = {
  Data: '#94a3b8',
  Dense: '#5b8def',
  Convolution: '#a77bff',
  Pooling: '#2fbfd0',
  Activation: '#f2b33d',
  Normalization: '#45c486',
  Shape: '#8d9bb5',
  Merge: '#ee6aa7',
  Sequence: '#f4834a',
}

export const fmtShape = (s: number[] | null | undefined) => (s ? `[${s.join(', ')}]` : '—')

export function fmtNum(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`
  return String(n)
}
