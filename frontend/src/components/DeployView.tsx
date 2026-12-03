import { useEffect, useRef, useState } from 'react'
import { api, type Deployment, type PredictResponse, type PublicSpec, type RunSummary } from '../api'
import { useStore } from '../store'
import { CopyBlock, Empty, Field, Spinner } from './ui'

function slug(s: string) {
  return s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 40) || 'model'
}

function Result({ res }: { res: PredictResponse | null }) {
  if (!res) return <div className="result empty-result">Prediction appears here</div>
  const p = res.prediction ?? res.predictions[0]
  if (p.completion !== undefined) {
    return (
      <div className="result">
        <pre className="sample">
          <span className="sample-prompt">{p.prompt}</span>
          {p.completion}
        </pre>
        <div className="muted small">
          {p.completion.length} characters · {res.latency_ms} ms
        </div>
      </div>
    )
  }
  if (p.top) {
    return (
      <div className="result">
        <div className="result-main">
          <span className="result-label">{p.label}</span>
          <span className="result-conf">{Math.round((p.confidence ?? 0) * 100)}% sure</span>
        </div>
        <div className="bars">
          {p.top.map((t) => (
            <div key={t.label} className="bar-row">
              <span>{t.label}</span>
              <div className="bar">
                <div style={{ width: `${t.probability * 100}%` }} />
              </div>
              <b>{(t.probability * 100).toFixed(1)}%</b>
            </div>
          ))}
        </div>
        <div className="muted small">{res.latency_ms} ms</div>
      </div>
    )
  }
  const v = p.value
  return (
    <div className="result">
      <div className="result-main">
        <span className="result-label">{Array.isArray(v) ? v.map((x) => x.toFixed(3)).join(', ') : v?.toFixed(4)}</span>
      </div>
      <div className="muted small">{res.latency_ms} ms</div>
    </div>
  )
}

function DrawPad({ spec, onImage }: { spec: PublicSpec; onImage: (dataUrl: string) => void }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const drawing = useRef(false)
  const dark = spec.background === 'black'
  const fileRef = useRef<HTMLInputElement>(null)
  const clear = () => {
    const ctx = ref.current!.getContext('2d')!
    ctx.fillStyle = dark ? '#000' : '#fff'
    ctx.fillRect(0, 0, 280, 280)
  }
  useEffect(clear, [dark])
  const pos = (e: React.PointerEvent) => {
    const r = ref.current!.getBoundingClientRect()
    return [((e.clientX - r.left) / r.width) * 280, ((e.clientY - r.top) / r.height) * 280]
  }
  const draw = (e: React.PointerEvent) => {
    if (!drawing.current) return
    const ctx = ref.current!.getContext('2d')!
    const [x, y] = pos(e)
    ctx.lineTo(x, y)
    ctx.strokeStyle = dark ? '#fff' : '#111'
    ctx.lineWidth = 20
    ctx.lineCap = 'round'
    ctx.lineJoin = 'round'
    ctx.stroke()
  }
  const loadFile = (f: File) => {
    const img = new Image()
    img.onload = () => {
      const ctx = ref.current!.getContext('2d')!
      clear()
      const s = Math.min(280 / img.width, 280 / img.height)
      ctx.drawImage(img, (280 - img.width * s) / 2, (280 - img.height * s) / 2, img.width * s, img.height * s)
      onImage(ref.current!.toDataURL('image/png'))
    }
    img.src = URL.createObjectURL(f)
  }
  return (
    <div className="drawpad">
      <canvas
        ref={ref}
        width={280}
        height={280}
        onPointerDown={(e) => {
          drawing.current = true
          const ctx = ref.current!.getContext('2d')!
          const [x, y] = pos(e)
          ctx.beginPath()
          ctx.moveTo(x, y)
          ;(e.target as HTMLElement).setPointerCapture(e.pointerId)
        }}
        onPointerMove={draw}
        onPointerUp={() => {
          drawing.current = false
          onImage(ref.current!.toDataURL('image/png'))
        }}
      />
      <div className="drawpad-actions">
        <button className="btn small ghost" onClick={clear}>
          Clear
        </button>
        <button className="btn small ghost" onClick={() => fileRef.current?.click()}>
          Upload image…
        </button>
        <input ref={fileRef} type="file" accept="image/*" hidden onChange={(e) => e.target.files?.[0] && loadFile(e.target.files[0])} />
      </div>
      <div className="muted small">
        {spec.channels === 1 ? 'Draw in the box — it predicts when you lift the pen.' : 'Upload a photo to classify it.'}
      </div>
    </div>
  )
}

function TabularForm({ spec, onSubmit }: { spec: PublicSpec; onSubmit: (row: Record<string, unknown>) => void }) {
  const [row, setRow] = useState<Record<string, unknown>>(() => {
    const r: Record<string, unknown> = {}
    Object.entries(spec.numeric ?? {}).forEach(([k, [m]]) => (r[k] = +m.toFixed(3)))
    Object.entries(spec.categorical ?? {}).forEach(([k, cats]) => (r[k] = cats[0]))
    return r
  })
  return (
    <form
      className="tab-form"
      onSubmit={(e) => {
        e.preventDefault()
        onSubmit(row)
      }}
    >
      <div className="grid2">
        {Object.keys(spec.numeric ?? {}).map((k) => (
          <Field key={k} label={k}>
            <input type="number" step="any" value={String(row[k])} onChange={(e) => setRow({ ...row, [k]: e.target.value === '' ? '' : Number(e.target.value) })} />
          </Field>
        ))}
        {Object.entries(spec.categorical ?? {}).map(([k, cats]) => (
          <Field key={k} label={k}>
            <select value={String(row[k])} onChange={(e) => setRow({ ...row, [k]: e.target.value })}>
              {cats.map((c) => (
                <option key={c}>{c}</option>
              ))}
            </select>
          </Field>
        ))}
      </div>
      <button className="btn primary">Predict {spec.target}</button>
    </form>
  )
}

function TextPrompt({ spec, onSubmit }: { spec: PublicSpec; onSubmit: (v: unknown) => void }) {
  const [prompt, setPrompt] = useState(spec.prompt ?? '')
  const [length, setLength] = useState(200)
  const [temp, setTemp] = useState(0.8)
  return (
    <form
      className="tab-form"
      onSubmit={(e) => {
        e.preventDefault()
        onSubmit({ prompt, max_new_tokens: length, temperature: temp })
      }}
    >
      <Field label="Start the text" help={`The model continues from here, one ${spec.tokenizer ? 'word piece' : 'character'} at a time.`}>
        <textarea rows={3} value={prompt} onChange={(e) => setPrompt(e.target.value)} spellCheck={false} />
      </Field>
      <div className="grid2">
        <Field label={`Length: ${length} ${spec.tokenizer ? 'word pieces' : 'characters'}`}>
          <input type="range" min={20} max={600} step={10} value={length} onChange={(e) => setLength(Number(e.target.value))} />
        </Field>
        <Field label={`Creativity: ${temp.toFixed(1)}`} help={temp < 0.4 ? 'Safe and repetitive' : temp > 1.1 ? 'Wild, more mistakes' : 'Balanced'}>
          <input type="range" min={0} max={1.5} step={0.1} value={temp} onChange={(e) => setTemp(Number(e.target.value))} />
        </Field>
      </div>
      <button className="btn primary">Write</button>
    </form>
  )
}

function SentenceInput({ spec, onSubmit }: { spec: PublicSpec; onSubmit: (v: unknown) => void }) {
  const [text, setText] = useState(spec.prompt ?? '')
  return (
    <form
      className="tab-form"
      onSubmit={(e) => {
        e.preventDefault()
        onSubmit(text)
      }}
    >
      <Field label="A sentence" help={`The model sorts it into ${spec.class_names?.join(' or ') ?? 'its classes'}.`}>
        <textarea rows={3} value={text} onChange={(e) => setText(e.target.value)} />
      </Field>
      <button className="btn primary">Sort it</button>
    </form>
  )
}

function VectorInput({ spec, example, onSubmit }: { spec: PublicSpec; example: unknown; onSubmit: (v: unknown) => void }) {
  const shape = spec.shape ?? []
  const [text, setText] = useState(JSON.stringify(example))
  const [err, setErr] = useState('')
  const wave = () => {
    const f = 0.5 + Math.random() * 1.5
    const ph = Math.random() * 6.28
    const a = 0.5 + Math.random()
    const vals = Array.from({ length: shape[0] }, (_, i) => [+(a * Math.sin(f * i * 0.2 + ph)).toFixed(3)])
    setText(JSON.stringify(vals))
    onSubmit(vals)
  }
  const submit = () => {
    try {
      setErr('')
      onSubmit(JSON.parse(text))
    } catch {
      setErr('Not valid JSON')
    }
  }
  if (shape.length === 1 && shape[0] <= 12) {
    const vals: number[] = (() => {
      try {
        const v = JSON.parse(text)
        return Array.isArray(v) ? v : []
      } catch {
        return []
      }
    })()
    return (
      <div className="tab-form">
        <div className="grid2">
          {Array.from({ length: shape[0] }, (_, i) => (
            <Field key={i} label={`x${i + 1}`}>
              <input
                type="number"
                step="any"
                value={vals[i] ?? 0}
                onChange={(e) => {
                  const next = [...vals]
                  next[i] = Number(e.target.value)
                  setText(JSON.stringify(next))
                }}
              />
            </Field>
          ))}
        </div>
        <button className="btn primary" onClick={submit}>
          Predict
        </button>
      </div>
    )
  }
  return (
    <div className="tab-form">
      <Field label={`Input values, shape [${shape.join(', ')}]`}>
        <textarea rows={5} value={text} onChange={(e) => setText(e.target.value)} spellCheck={false} />
      </Field>
      {err && <div className="callout error">{err}</div>}
      <div className="tool-row">
        <button className="btn primary" onClick={submit}>
          Predict
        </button>
        {shape.length === 2 && shape[1] === 1 && (
          <button className="btn ghost" onClick={wave}>
            Try a random wave
          </button>
        )}
      </div>
    </div>
  )
}

function Playground({ dep }: { dep: Deployment }) {
  const [res, setRes] = useState<PredictResponse | null>(null)
  const [busy, setBusy] = useState(false)
  const notify = useStore((s) => s.notify)
  useEffect(() => setRes(null), [dep.name])
  const run = async (inputs: unknown) => {
    setBusy(true)
    try {
      setRes(await api.predict(dep.name, inputs))
    } catch (e) {
      notify((e as Error).message, 'error')
    } finally {
      setBusy(false)
    }
  }
  const spec = dep.spec
  return (
    <div className="playground">
      <div className="pg-input">
        {spec.kind === 'image' ? (
          <DrawPad spec={spec} onImage={run} />
        ) : spec.kind === 'tabular' ? (
          <TabularForm spec={spec} onSubmit={run} />
        ) : spec.kind === 'text' ? (
          <TextPrompt spec={spec} onSubmit={run} />
        ) : spec.kind === 'sentences' ? (
          <SentenceInput spec={spec} onSubmit={run} />
        ) : (
          <VectorInput spec={spec} example={dep.example} onSubmit={run} />
        )}
      </div>
      <div className="pg-output">
        {busy && !res ? <Spinner /> : <Result res={res} />}
      </div>
    </div>
  )
}

function Snippets({ dep }: { dep: Deployment }) {
  const url = `${window.location.origin}${dep.url}`
  const [tab, setTab] = useState<'curl' | 'python' | 'js'>('curl')
  const isImg = dep.spec.kind === 'image'
  const body = JSON.stringify({ inputs: dep.example })
  const field = dep.spec.kind === 'text' ? '["text"]' : ''
  const jsField = dep.spec.kind === 'text' ? '.text' : ''
  const code = {
    curl: isImg
      ? `curl -X POST ${url}/image -F file=@picture.png`
      : `curl -X POST ${url} \\\n  -H 'Content-Type: application/json' \\\n  -d '${body}'`,
    python: isImg
      ? `import requests\n\nwith open("picture.png", "rb") as f:\n    r = requests.post("${url}/image", files={"file": f})\nprint(r.json()["prediction"])`
      : `import requests\n\nr = requests.post("${url}", json=${body})\nprint(r.json()["prediction"]${field})`,
    js: isImg
      ? `const form = new FormData()\nform.append('file', fileInput.files[0])\nconst r = await fetch('${url}/image', { method: 'POST', body: form })\nconsole.log((await r.json()).prediction)`
      : `const r = await fetch('${url}', {\n  method: 'POST',\n  headers: { 'Content-Type': 'application/json' },\n  body: JSON.stringify(${body}),\n})\nconsole.log((await r.json()).prediction${jsField})`,
  }
  return (
    <div>
      <div className="segmented small-seg">
        {(['curl', 'python', 'js'] as const).map((t) => (
          <button key={t} className={tab === t ? 'active' : ''} onClick={() => setTab(t)}>
            {t === 'js' ? 'JavaScript' : t === 'python' ? 'Python' : 'cURL'}
          </button>
        ))}
      </div>
      <CopyBlock text={code[tab]} />
    </div>
  )
}

export default function DeployView() {
  const project = useStore((s) => s.project)
  const notify = useStore((s) => s.notify)
  const [runs, setRuns] = useState<RunSummary[]>([])
  const [deps, setDeps] = useState<Deployment[]>([])
  const [sel, setSel] = useState<string | null>(null)
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)

  const refresh = async () => {
    if (!project) return
    const [r, d] = await Promise.all([api.runs(project.id), api.deployments()])
    const usable = r.filter((x) => x.best && (x.status === 'completed' || x.status === 'stopped'))
    setRuns(usable)
    setDeps(d)
    return usable
  }
  useEffect(() => {
    refresh().then((u) => {
      if (u?.length) setSel((s) => s ?? u[0].id)
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project?.id])
  useEffect(() => setName(slug(project?.name ?? 'model')), [project?.name])

  if (!project) return null
  const run = runs.find((r) => r.id === sel)
  const dep = deps.find((d) => d.run_id === sel)

  const doDeploy = async () => {
    if (!run) return
    setBusy(true)
    try {
      await api.deploy(run.id, name)
      notify('Model is live!', 'success')
      await refresh()
    } catch (e) {
      notify((e as Error).message, 'error')
    } finally {
      setBusy(false)
    }
  }

  const takeOffline = async (endpoint: string) => {
    setBusy(true)
    try {
      await api.undeploy(endpoint)
      notify(`/${endpoint} is offline. Your trained model is still here: deploy it again any time.`, 'success')
      await refresh()
    } catch (e) {
      notify((e as Error).message, 'error')
    } finally {
      setBusy(false)
    }
  }

  const metric = (r: RunSummary) =>
    r.best?.val_ppl !== undefined
      ? `perplexity ${r.best.val_ppl.toFixed(2)}`
      : r.best?.val_acc !== undefined
        ? `${(r.best.val_acc * 100).toFixed(1)}% accuracy`
        : `val loss ${r.best?.val_loss?.toFixed(4)}`

  return (
    <div className="deploy">
      <aside className="deploy-side">
        <div className="section-title">Trained models</div>
        {runs.length === 0 && <div className="muted small">Train a model first — finished runs show up here.</div>}
        {runs.map((r) => {
          const live = deps.find((d) => d.run_id === r.id)
          return (
            <button key={r.id} className={`run-card ${r.id === sel ? 'active' : ''}`} onClick={() => setSel(r.id)}>
              <div className="run-card-top">
                <b>{metric(r)}</b>
                {live && <span className="live">live</span>}
              </div>
              <div className="muted small">
                {r.dataset_name} · {r.epoch} epochs · {new Date(r.created * 1000).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })}
              </div>
            </button>
          )
        })}

        {deps.length > 0 && (
          <>
            <div className="section-title">All live endpoints</div>
            {deps.map((d) => (
              <div key={d.name} className="dep-row">
                <div>
                  <code>/{d.name}</code>
                  <div className="muted small">
                    {d.project_name} · {d.calls} calls
                  </div>
                </div>
                <button className="btn small ghost" title="Stop serving this endpoint" onClick={() => takeOffline(d.name)} disabled={busy}>
                  Take offline
                </button>
              </div>
            ))}
          </>
        )}
      </aside>

      <main className="deploy-main">
        {!run ? (
          <Empty title="Nothing to deploy yet">Go to the Train tab and train your model. When it finishes, deploy it here with one click.</Empty>
        ) : (
          <>
            <section className="card">
              <div className="card-title">1 · Serve it as an API</div>
              {dep ? (
                <>
                  <div className="endpoint">
                    <span className="method">POST</span>
                    <code>
                      {window.location.origin}
                      {dep.url}
                    </code>
                    <span className="live">live</span>
                  </div>
                  <div className="endpoint-status">
                    <span className="muted small">
                      Only this computer can call it. It stays live, even after Brick restarts, until you take it offline.
                    </span>
                    <button className="btn small danger ghost" onClick={() => takeOffline(dep.name)} disabled={busy}>
                      ■ Take offline
                    </button>
                  </div>
                  <Snippets dep={dep} />
                </>
              ) : (
                <div className="deploy-form">
                  <Field label="Endpoint name">
                    <input value={name} onChange={(e) => setName(slug(e.target.value))} />
                  </Field>
                  <button className="btn primary big" onClick={doDeploy} disabled={busy}>
                    {busy ? <Spinner /> : '🚀'} Deploy
                  </button>
                </div>
              )}
            </section>

            {dep && (
              <section className="card">
                <div className="card-title">2 · Try it</div>
                <Playground key={dep.name} dep={dep} />
              </section>
            )}

            <section className="card">
              <div className="card-title">{dep ? '3' : '2'} · Take it anywhere</div>
              <div className="exports">
                <a className="export primary" href={api.exportUrl(run.id, 'bundle', name)} download>
                  <b>Deploy bundle (.zip)</b>
                  <span>FastAPI server + Dockerfile + weights. Runs anywhere Docker does.</span>
                </a>
                <a className="export" href={api.exportUrl(run.id, 'pytorch', name)} download>
                  <b>PyTorch code (.py)</b>
                  <span>Your model as a readable nn.Module</span>
                </a>
                <a className="export" href={api.exportUrl(run.id, 'weights', name)} download>
                  <b>Weights (.pt)</b>
                  <span>state_dict for the code above</span>
                </a>
                <a className="export" href={api.exportUrl(run.id, 'onnx', name)} download>
                  <b>ONNX (.onnx)</b>
                  <span>For ONNX Runtime, TensorRT, browsers, mobile</span>
                </a>
                <a className="export" href={api.exportUrl(run.id, 'torchscript', name)} download>
                  <b>TorchScript (.pt)</b>
                  <span>Load in C++ / LibTorch without Python source</span>
                </a>
              </div>
            </section>
          </>
        )}
      </main>
    </div>
  )
}
