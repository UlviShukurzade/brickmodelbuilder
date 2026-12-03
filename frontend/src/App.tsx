import { useEffect, useMemo, useRef, useState } from 'react'
import { ReactFlowProvider } from '@xyflow/react'
import { api, type HubModel, type ProjectSummary, type Template } from './api'
import { useStore } from './store'
import Editor from './components/Editor'
import TrainView from './components/TrainView'
import DeployView from './components/DeployView'
import { Modal, Spinner } from './components/ui'

/** Re-analyze the graph (shapes, errors) whenever it changes. */
function useAnalysis() {
  const nodes = useStore((s) => s.nodes)
  const edges = useStore((s) => s.edges)
  const dataset = useStore((s) => s.project?.dataset ?? null)
  const sig = useMemo(
    () =>
      JSON.stringify([
        nodes.map((n) => [n.id, n.data.brick, n.data.params, n.data.pretrained ?? null, Math.round(n.position.x / 40)]),
        edges.map((e) => [e.source, e.target]),
        dataset,
      ]),
    [nodes, edges, dataset],
  )
  useEffect(() => {
    if (!nodes.length) return
    let cancelled = false
    const t = setTimeout(async () => {
      try {
        const res = await api.analyze(useStore.getState().graph(), dataset)
        if (!cancelled) useStore.setState({ analysis: res })
      } catch {
        /* backend restarting; next edit retries */
      }
    }, 180)
    return () => {
      cancelled = true
      clearTimeout(t)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sig])
}

/** Save the project shortly after any change. */
function useAutosave() {
  const project = useStore((s) => s.project)
  const nodes = useStore((s) => s.nodes)
  const edges = useStore((s) => s.edges)
  const first = useRef(true)
  const sig = useMemo(
    () =>
      project
        ? JSON.stringify([project.id, project.name, project.dataset, project.training, useStore.getState().graph()])
        : '',
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [project, nodes, edges],
  )
  const lastId = useRef<string | null>(null)
  useEffect(() => {
    if (!project) return
    if (first.current || lastId.current !== project.id) {
      first.current = false
      lastId.current = project.id
      return
    }
    useStore.setState({ saving: 'saving' })
    const t = setTimeout(async () => {
      const s = useStore.getState()
      if (!s.project) return
      try {
        await api.saveProject({
          id: s.project.id,
          name: s.project.name,
          graph: s.graph(),
          dataset: s.project.dataset,
          training: s.project.training,
        })
        useStore.setState({ saving: 'saved' })
      } catch {
        useStore.setState({ saving: 'error' })
      }
    }, 700)
    return () => clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sig])
}

function TemplateGallery({ onClose, closable }: { onClose: () => void; closable: boolean }) {
  const [templates, setTemplates] = useState<Template[] | null>(null)
  const [projects, setProjects] = useState<ProjectSummary[]>([])
  const [busy, setBusy] = useState<string | null>(null)
  const { openProject, notify } = useStore.getState()
  useEffect(() => {
    api.templates().then(setTemplates)
    api.projects().then(setProjects)
  }, [])
  const create = async (t: Template) => {
    setBusy(t.id)
    try {
      const p = await api.createProject(t.id)
      await openProject(p.id)
      onClose()
    } catch (e) {
      notify((e as Error).message, 'error')
    } finally {
      setBusy(null)
    }
  }
  return (
    <Modal title="Start a new model" onClose={closable ? onClose : () => {}} wide>
      <div className="section-title first">Build your own</div>
      <div className="tpl-grid">
        {templates?.map((t) => (
          <button key={t.id} className="tpl" onClick={() => create(t)} disabled={!!busy}>
            <MiniGraph t={t} />
            <div className="tpl-info">
              <div className="tpl-name">
                {t.name} {busy === t.id && <Spinner />}
              </div>
              <div className="tpl-sub">{t.subtitle}</div>
              <div className="tpl-desc">{t.description}</div>
            </div>
          </button>
        )) ?? <Spinner />}
      </div>
      <ModelGallery onOpened={onClose} />
      {projects.length > 0 && (
        <>
          <div className="section-title">Or open a recent project</div>
          <div className="recent">
            {projects.slice(0, 8).map((p) => (
              <button
                key={p.id}
                className="recent-item"
                onClick={async () => {
                  await openProject(p.id)
                  onClose()
                }}
              >
                <b>{p.name}</b>
                <span>{new Date(p.updated * 1000).toLocaleDateString()}</span>
              </button>
            ))}
          </div>
        </>
      )}
    </Modal>
  )
}

const FAMILY_ICON: Record<string, string> = {
  resnet: '▦',
  timm_resnet: '▦',
  timm_mobilenetv2: '▤',
  vit: '◫',
  gpt2: '✎',
  gpt_neo: '✎',
  distilbert: '❝',
  bert: '❝',
}
const busyState = (m: HubModel) => m.state === 'checking' || m.state === 'downloading' || m.state === 'converting'
const mb = (n?: number) => `${Math.round((n ?? 0) / 1e6).toLocaleString()} MB`

/** Models trained by others, downloaded from Hugging Face and laid out as bricks. */
function ModelGallery({ onOpened }: { onOpened: () => void }) {
  const [models, setModels] = useState<HubModel[] | null>(null)
  const [repo, setRepo] = useState('')
  const [opening, setOpening] = useState<string | null>(null)
  const { openProject, notify } = useStore.getState()
  const refresh = () => api.models().then(setModels).catch(() => {})
  useEffect(() => {
    refresh()
  }, [])
  const working = models?.some(busyState)
  useEffect(() => {
    if (!working) return
    const t = setInterval(refresh, 800)
    return () => clearInterval(t)
  }, [working])

  const download = async (r: string) => {
    try {
      await api.downloadModel(r)
      setRepo('')
      refresh()
    } catch (e) {
      notify((e as Error).message, 'error')
    }
  }
  const open = async (m: HubModel) => {
    setOpening(m.key)
    try {
      const p = await api.createFromModel(m.key)
      await openProject(p.id)
      onOpened()
    } catch (e) {
      notify((e as Error).message, 'error')
    } finally {
      setOpening(null)
    }
  }

  const card = (m: HubModel) => (
    <div key={m.key} className={`tpl model-card ${m.state}`}>
      <div className="model-icon" aria-hidden>
        {FAMILY_ICON[m.family] ?? '⬇'}
      </div>
      <div className="tpl-info">
        <div className="tpl-name">{m.name}</div>
        <div className="tpl-sub">{m.subtitle}</div>
        {m.description && <div className="tpl-desc">{m.description}</div>}
        <div className="model-action">
          {m.state === 'ready' ? (
            <button className="btn small primary" onClick={() => open(m)} disabled={!!opening}>
              {opening === m.key ? <Spinner /> : 'Open'}
            </button>
          ) : busyState(m) ? (
            <div className="model-progress">
              <div className="bar">
                <span style={{ width: `${m.total ? Math.round(((m.done ?? 0) / m.total) * 100) : m.state === 'converting' ? 100 : 4}%` }} />
              </div>
              <span>
                {m.state === 'checking'
                  ? 'Checking the model…'
                  : m.state === 'converting'
                    ? 'Turning it into bricks…'
                    : `Downloading ${mb(m.done)} of ${mb(m.total)}`}
              </span>
            </div>
          ) : (
            <>
              {m.state === 'error' && <div className="model-error">{m.error}</div>}
              <button className="btn small" onClick={() => download(m.repo)}>
                {m.state === 'error' ? 'Try again' : `Download${m.size ? ` (${m.size})` : ''}`}
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  )

  return (
    <>
      <div className="section-title">Or look inside a trained model</div>
      <p className="gallery-note">
        Download a model someone else trained from Hugging Face. Brick lays it out as bricks, with everything it learned, so you can see
        what each part does to your example. Then teach it something new.
      </p>
      {!models && <Spinner />}
      {(
        [
          ['small', 'Small: quick on most computers'],
          ['big', 'Bigger: need more memory and patience'],
          ['other', 'Other models you asked for'],
        ] as const
      ).map(([group, title]) => {
        const list = models?.filter((m) => (m.group ?? 'other') === group) ?? []
        return list.length ? (
          <div key={group}>
            <div className="model-group">{title}</div>
            <div className="tpl-grid">{list.map(card)}</div>
          </div>
        ) : null
      })}
      <form
        className="hub-form"
        onSubmit={(e) => {
          e.preventDefault()
          if (repo.trim()) download(repo.trim())
        }}
      >
        <input value={repo} onChange={(e) => setRepo(e.target.value)} placeholder="Another model's name on Hugging Face, e.g. roneneldan/TinyStories-3M" />
        <button className="btn small" disabled={!repo.trim()}>
          Download
        </button>
      </form>
      <div className="hub-note">
        Works with ResNet, MobileNetV2, ViT and DeiT, GPT-2 and GPT-Neo, BERT and DistilBERT models up to 1.2 GB. Only the weights are
        downloaded, in a format that can't run code.
      </div>
    </>
  )
}

function MiniGraph({ t }: { t: Template }) {
  const specs = useStore((s) => s.specs)
  const colors: Record<string, string> = {
    Data: '#94a3b8', Dense: '#5b8def', Convolution: '#a77bff', Pooling: '#2fbfd0', Activation: '#f2b33d',
    Normalization: '#45c486', Shape: '#8d9bb5', Merge: '#ee6aa7', Sequence: '#f4834a',
  }
  const ns = t.graph.nodes
  const xs = ns.map((n) => n.position.x)
  const ys = ns.map((n) => n.position.y)
  const minX = Math.min(...xs)
  const maxX = Math.max(...xs) + 180
  const minY = Math.min(...ys)
  const maxY = Math.max(...ys) + 50
  return (
    <svg className="mini-graph" viewBox={`${minX - 20} ${minY - 20} ${maxX - minX + 40} ${maxY - minY + 40}`} preserveAspectRatio="xMidYMid meet">
      {t.graph.edges.map((e, i) => {
        const a = ns.find((n) => n.id === e.source)!
        const b = ns.find((n) => n.id === e.target)!
        return <line key={i} x1={a.position.x + 90} y1={a.position.y + 44} x2={b.position.x + 90} y2={b.position.y} stroke="#3a4150" strokeWidth={6} />
      })}
      {ns.map((n) => (
        <rect key={n.id} x={n.position.x} y={n.position.y} width={180} height={44} rx={10} fill={colors[specs[n.type]?.category] ?? '#666'} opacity={0.85} />
      ))}
    </svg>
  )
}

function TopBar({ onNew }: { onNew: () => void }) {
  const project = useStore((s) => s.project)
  const tab = useStore((s) => s.tab)
  const saving = useStore((s) => s.saving)
  const analysis = useStore((s) => s.analysis)
  const system = useStore((s) => s.system)
  const { setTab, setProjectName } = useStore.getState()
  const gpu = system?.devices.includes('cuda') ? 'CUDA GPU' : system?.devices.includes('mps') ? 'Apple GPU' : 'CPU'
  return (
    <header className="topbar">
      <div className="brand">
        <svg width="24" height="24" viewBox="0 0 64 64" aria-hidden>
          <rect x="4" y="6" width="16" height="52" rx="6.5" fill="#5b8def" />
          <rect x="23" y="6" width="29" height="22" rx="6.5" fill="#f2b33d" />
          <rect x="23" y="31" width="37" height="27" rx="7.5" fill="#f26b3a" />
        </svg>
        <span>Brick</span>
      </div>
      {project && (
        <input
          className="project-name"
          value={project.name}
          onChange={(e) => setProjectName(e.target.value)}
          aria-label="Project name"
        />
      )}
      <nav className="tabs">
        {(
          [
            ['build', 'Build'],
            ['train', 'Train'],
            ['deploy', 'Deploy'],
          ] as const
        ).map(([k, label], i) => (
          <button key={k} className={tab === k ? 'active' : ''} onClick={() => setTab(k)}>
            <span className="step">{i + 1}</span>
            {label}
            {k === 'build' && analysis && !analysis.ok && <span className="tab-dot" />}
          </button>
        ))}
      </nav>
      <div className="topbar-right">
        <span className={`save-state ${saving}`}>
          {saving === 'saving' ? 'Saving…' : saving === 'error' ? 'Not saved' : saving === 'saved' ? 'Saved' : ''}
        </span>
        <span className="device-chip" title={`PyTorch ${system?.torch}`}>
          {gpu}
        </span>
        <button className="btn ghost small" onClick={onNew}>
          Projects
        </button>
      </div>
    </header>
  )
}

function Toast() {
  const toast = useStore((s) => s.toast)
  if (!toast) return null
  return (
    <div className={`toast ${toast.kind}`} onClick={() => useStore.setState({ toast: null })}>
      {toast.msg}
    </div>
  )
}

export default function App() {
  const project = useStore((s) => s.project)
  const tab = useStore((s) => s.tab)
  const catalog = useStore((s) => s.catalog)
  const [gallery, setGallery] = useState(false)
  const [error, setError] = useState<string | null>(null)
  useAnalysis()
  useAutosave()

  useEffect(() => {
    ;(async () => {
      try {
        await useStore.getState().init()
        let last: string | null = null
        try {
          last = localStorage.getItem('brick:lastProject')
        } catch {
          /* storage unavailable */
        }
        if (last) {
          try {
            await useStore.getState().openProject(last)
            return
          } catch {
            /* project deleted */
          }
        }
        const projects = await api.projects()
        if (projects[0]) await useStore.getState().openProject(projects[0].id)
        else setGallery(true)
      } catch {
        setError('Can’t reach the Brick backend. Start it with `uv run brick` in the backend folder.')
      }
    })()
  }, [])

  if (error) {
    return (
      <div className="boot">
        <div className="callout error">{error}</div>
      </div>
    )
  }
  if (!catalog) {
    return (
      <div className="boot">
        <Spinner />
      </div>
    )
  }

  return (
    <div className="app dark">
      <TopBar onNew={() => setGallery(true)} />
      <div className="main">
        {project && (
          <>
            <div className="view" hidden={tab !== 'build'}>
              <ReactFlowProvider>
                <Editor />
              </ReactFlowProvider>
            </div>
            {tab === 'train' && <TrainView />}
            {tab === 'deploy' && <DeployView />}
          </>
        )}
      </div>
      {(gallery || !project) && <TemplateGallery onClose={() => setGallery(false)} closable={!!project} />}
      <Toast />
    </div>
  )
}
