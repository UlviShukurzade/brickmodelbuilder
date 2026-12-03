import { useEffect, useRef, useState } from 'react'
import { api, type ColumnInfo, type RunState, type RunSummary, type TextSample } from '../api'
import { fmtNum, fmtShape, outputLinear, useStore } from '../store'
import { Boundary, Confusion, LineChart, Scatter } from './charts'
import DatasetPicker from './DatasetPicker'
import { Empty, Field, Spinner, Stat } from './ui'

const ACTIVE = new Set(['queued', 'preparing', 'running'])

export function useRun(runId: string | null) {
  const [state, setState] = useState<RunState | null>(null)
  useEffect(() => {
    setState(null)
    if (!runId) return
    let alive = true
    let cur: RunState | null = null
    let timer: ReturnType<typeof setTimeout>
    const tick = async () => {
      try {
        const next = await api.run(runId, cur?.steps.length ?? 0, cur?.logs.length ?? 0)
        if (!alive) return
        cur = cur
          ? { ...next, steps: [...cur.steps, ...next.steps], logs: [...cur.logs, ...next.logs] }
          : next
        setState(cur)
        if (ACTIVE.has(next.status)) timer = setTimeout(tick, 600)
      } catch {
        if (alive) timer = setTimeout(tick, 2000)
      }
    }
    tick()
    return () => {
      alive = false
      clearTimeout(timer)
    }
  }, [runId])
  return state
}

function CsvOptions() {
  const ds = useStore((s) => s.project?.dataset)
  const info = useStore((s) => s.datasetInfo)
  const setDataset = useStore((s) => s.setDataset)
  const [cols, setCols] = useState<ColumnInfo[]>([])
  useEffect(() => {
    if (!ds?.id.startsWith('csv:')) return
    fetch(`/api/datasets/upload/${ds.id.split(':')[1]}`)
      .then((r) => r.json())
      .then((m) => setCols(m.columns ?? []))
  }, [ds?.id])
  if (!ds?.id.startsWith('csv:')) return null
  const exclude = new Set(ds.exclude ?? [])
  return (
    <div className="card">
      <Field label="Column to predict">
        <select value={ds.target} onChange={(e) => setDataset({ ...ds, target: e.target.value, task: undefined })}>
          {cols.map((c) => (
            <option key={c.name}>{c.name}</option>
          ))}
        </select>
      </Field>
      <Field label="Task" help={info?.task === 'classification' ? `${info.class_names?.length} classes` : 'Predict a number'}>
        <div className="segmented">
          {['classification', 'regression'].map((t) => (
            <button key={t} className={info?.task === t ? 'active' : ''} onClick={() => setDataset({ ...ds, task: t })}>
              {t}
            </button>
          ))}
        </div>
      </Field>
      <Field label="Input columns" help="Untick ID-like columns that shouldn't be used as features.">
        <div className="col-list">
          {cols
            .filter((c) => c.name !== ds.target)
            .map((c) => (
              <label key={c.name} className={info?.dropped?.includes(c.name) ? 'dropped' : ''}>
                <input
                  type="checkbox"
                  checked={!exclude.has(c.name)}
                  onChange={(e) => {
                    const next = new Set(exclude)
                    if (e.target.checked) next.delete(c.name)
                    else next.add(c.name)
                    setDataset({ ...ds, exclude: [...next] })
                  }}
                />
                <span>{c.name}</span>
                <em>{info?.dropped?.includes(c.name) ? 'free text — skipped' : c.numeric ? 'number' : `${c.unique} values`}</em>
              </label>
            ))}
        </div>
      </Field>
    </div>
  )
}

function TextSamples({ samples, live }: { samples: TextSample[]; live: boolean }) {
  const [pick, setPick] = useState<number | null>(null)
  const i = pick !== null && pick < samples.length ? pick : samples.length - 1
  const s = samples[i]
  const label = (x: TextSample) => (x.best ? 'best' : x.epoch === 0 ? 'start' : `epoch ${x.epoch}`)
  return (
    <div className="card span2">
      <div className="card-title">
        Text it writes {live && <span className="live">live</span>}
        <div className="segmented small-seg sample-tabs">
          {samples.map((x, j) => (
            <button key={j} className={j === i ? 'active' : ''} onClick={() => setPick(j === samples.length - 1 ? null : j)}>
              {label(x)}
            </button>
          ))}
        </div>
      </div>
      <pre className="sample">
        <span className="sample-prompt">{s.prompt}</span>
        {s.text}
      </pre>
      <div className="muted small">
        {s.epoch === 0 && !s.best
          ? 'Before training: random characters.'
          : s.best
            ? 'Written by the saved checkpoint. Try your own prompts on the Deploy tab.'
            : `After ${s.epoch} epoch${s.epoch > 1 ? 's' : ''}.`}{' '}
        The highlighted start is the prompt; the rest is the model, one character at a time.
      </div>
    </div>
  )
}

function Settings({ running }: { running: boolean }) {
  const t = useStore((s) => s.project?.training)
  const system = useStore((s) => s.system)
  const info = useStore((s) => s.datasetInfo)
  const setTraining = useStore((s) => s.setTraining)
  if (!t) return null
  const num = (k: keyof typeof t, v: string, int = true) => {
    const n = int ? parseInt(v, 10) : parseFloat(v)
    if (Number.isFinite(n) && n > 0) setTraining({ [k]: n })
  }
  return (
    <fieldset className="card settings" disabled={running}>
      <div className="grid2">
        <Field label="Epochs" help="Passes over the data">
          <input type="number" min={1} value={t.epochs} onChange={(e) => num('epochs', e.target.value)} />
        </Field>
        <Field label="Batch size">
          <select value={t.batch_size} onChange={(e) => num('batch_size', e.target.value)}>
            {[16, 32, 64, 128, 256, 512].map((b) => (
              <option key={b}>{b}</option>
            ))}
          </select>
        </Field>
        <Field label="Learning rate" help="How big each update step is">
          <select value={t.lr} onChange={(e) => num('lr', e.target.value, false)}>
            {[0.1, 0.03, 0.01, 0.003, 0.002, 0.001, 0.0003, 0.0001].map((v) => (
              <option key={v} value={v}>
                {v}
              </option>
            ))}
          </select>
        </Field>
        <Field label="Optimizer">
          <select value={t.optimizer} onChange={(e) => setTraining({ optimizer: e.target.value })}>
            <option value="adam">Adam</option>
            <option value="adamw">AdamW</option>
            <option value="sgd">SGD + momentum</option>
            <option value="rmsprop">RMSprop</option>
          </select>
        </Field>
        <Field label="LR schedule">
          <select value={t.scheduler} onChange={(e) => setTraining({ scheduler: e.target.value })}>
            <option value="none">Constant</option>
            <option value="cosine">Cosine decay</option>
            <option value="step">Step decay</option>
          </select>
        </Field>
        <Field label="Device">
          <select value={t.device} onChange={(e) => setTraining({ device: e.target.value })}>
            <option value="auto">Auto</option>
            {system?.devices.map((d) => (
              <option key={d} value={d}>
                {d === 'mps' ? 'Apple GPU (MPS)' : d === 'cuda' ? 'NVIDIA GPU' : 'CPU'}
              </option>
            ))}
          </select>
        </Field>
      </div>
      <details>
        <summary>More options</summary>
        <div className="grid2">
          <Field label="Use % of data" help="Lower it for quick experiments">
            <select value={t.data_fraction} onChange={(e) => setTraining({ data_fraction: parseFloat(e.target.value) })}>
              {[1, 0.5, 0.25, 0.1, 0.05].map((v) => (
                <option key={v} value={v}>
                  {v * 100}%
                </option>
              ))}
            </select>
          </Field>
          <Field label="Validation split">
            <select value={t.val_split} onChange={(e) => setTraining({ val_split: parseFloat(e.target.value) })}>
              {[0.1, 0.15, 0.2, 0.3].map((v) => (
                <option key={v} value={v}>
                  {v * 100}%
                </option>
              ))}
            </select>
          </Field>
          <Field label="Weight decay">
            <select value={t.weight_decay} onChange={(e) => setTraining({ weight_decay: parseFloat(e.target.value) })}>
              {[0, 0.0001, 0.001, 0.01, 0.05].map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Gradient clip">
            <select value={t.clip_grad} onChange={(e) => setTraining({ clip_grad: parseFloat(e.target.value) })}>
              {[0, 0.5, 1, 5].map((v) => (
                <option key={v} value={v}>
                  {v === 0 ? 'off' : v}
                </option>
              ))}
            </select>
          </Field>
          {info?.kind === 'image' && (
            <label className="check">
              <input type="checkbox" checked={t.augment} onChange={(e) => setTraining({ augment: e.target.checked })} />
              Augment images (flips + shifts)
            </label>
          )}
        </div>
      </details>
    </fieldset>
  )
}

function RunPanel({ run }: { run: RunState }) {
  const cls = run.task === 'classification'
  const lm = run.task === 'next_token'
  const last = run.metrics[run.metrics.length - 1]
  const statusText: Record<string, string> = {
    queued: 'Queued',
    preparing: 'Preparing data…',
    running: `Training · epoch ${Math.min(run.epoch + 1, run.epochs)} of ${run.epochs}`,
    completed: 'Finished',
    stopped: 'Stopped',
    failed: 'Failed',
  }
  const logRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight })
  }, [run.logs.length])
  const pct = (v?: number) => (v === undefined ? '—' : `${(v * 100).toFixed(1)}%`)
  const eta =
    run.status === 'running' && run.metrics.length
      ? Math.round((run.metrics.reduce((a, m) => a + m.time, 0) / run.metrics.length) * (run.epochs - run.epoch))
      : null

  return (
    <div className="run-panel">
      <div className="run-head">
        <div className={`status-pill ${run.status}`}>
          {ACTIVE.has(run.status) && <Spinner />}
          {statusText[run.status]}
        </div>
        <div className="muted">
          {run.dataset_name} · {fmtNum(run.params)} params · {run.device?.toUpperCase()}
          {eta !== null && eta > 0 && ` · ~${eta < 60 ? `${eta}s` : `${Math.round(eta / 60)}m`} left`}
        </div>
      </div>
      <div className="progress">
        <div style={{ width: `${Math.round(run.progress * 100)}%` }} />
      </div>
      {run.error && <div className="callout error">{run.error}</div>}

      <div className="stats">
        {lm ? (
          <>
            <Stat
              label="Perplexity"
              value={last?.val_ppl?.toFixed(2) ?? '—'}
              sub={run.best?.val_ppl !== undefined ? `best ${run.best.val_ppl.toFixed(2)} · lower is better` : 'lower is better'}
              tone="good"
            />
            <Stat label="Next-character accuracy" value={pct(last?.val_acc)} sub="on validation text" />
          </>
        ) : cls ? (
          <>
            <Stat label="Val accuracy" value={pct(last?.val_acc)} sub={run.best?.val_acc !== undefined ? `best ${pct(run.best.val_acc)}` : undefined} tone="good" />
            <Stat label="Train accuracy" value={pct(last?.train_acc)} />
          </>
        ) : (
          <Stat label="Val MAE (normalized)" value={last?.val_mae?.toFixed(4) ?? '—'} tone="good" />
        )}
        <Stat label="Val loss" value={last?.val_loss?.toFixed(4) ?? '—'} sub={run.best?.val_loss !== undefined ? `best ${run.best.val_loss.toFixed(4)}` : undefined} />
        {lm ? (
          <Stat
            label="Speed"
            value={run.throughput ? `${fmtNum(Math.round(run.throughput * (run.info.input_shape?.[0] ?? 1)))}/s` : '—'}
            sub="characters per second"
          />
        ) : (
          <Stat label="Speed" value={run.throughput ? `${fmtNum(Math.round(run.throughput))}/s` : '—'} sub="examples per second" />
        )}
      </div>

      <div className="charts">
        <div className="card">
          <div className="card-title">Loss</div>
          <LineChart
            logY
            series={[
              { name: 'train (live)', color: '#5b8def', points: run.steps.map((s) => [s.epoch, s.loss]) },
              { name: 'validation', color: '#f4834a', points: run.metrics.map((m) => [m.epoch, m.val_loss]), dots: true },
            ]}
            yFormat={(v) => (v >= 1 ? v.toFixed(1) : v.toPrecision(2))}
          />
        </div>
        {(cls || lm) && (
          <div className="card">
            <div className="card-title">{lm ? 'Next-character accuracy' : 'Accuracy'}</div>
            <LineChart
              yMax={1}
              series={[
                { name: 'train', color: '#5b8def', points: run.metrics.map((m) => [m.epoch, m.train_acc ?? 0]), dots: true },
                { name: 'validation', color: '#45c486', points: run.metrics.map((m) => [m.epoch, m.val_acc ?? 0]), dots: true },
              ]}
              yFormat={(v) => `${Math.round(v * 100)}%`}
            />
          </div>
        )}
      </div>

      {(run.insights.boundary || run.insights.confusion || run.insights.gallery || run.insights.pred_vs_actual || run.insights.samples) && (
        <div className="insights">
          {run.insights.samples?.length ? <TextSamples samples={run.insights.samples} live={ACTIVE.has(run.status)} /> : null}
          {run.insights.boundary && (
            <div className="card">
              <div className="card-title">Decision boundary {ACTIVE.has(run.status) && <span className="live">live</span>}</div>
              <Boundary data={run.insights.boundary} classNames={run.info.class_names ?? undefined} />
            </div>
          )}
          {run.insights.confusion?.labels && (
            <div className="card">
              <div className="card-title">Confusion matrix (validation)</div>
              <Confusion data={run.insights.confusion} />
            </div>
          )}
          {run.insights.pred_vs_actual && (
            <div className="card">
              <div className="card-title">Predicted vs actual</div>
              <Scatter data={run.insights.pred_vs_actual} />
            </div>
          )}
          {run.insights.gallery && (
            <div className="card span2">
              <div className="card-title">Sample predictions</div>
              <div className="gallery">
                {run.insights.gallery.map((g, i) => (
                  <figure key={i} className={g.pred === g.true ? 'right' : 'wrong'}>
                    <img src={g.img} alt={g.true} />
                    <figcaption>
                      <b>{g.pred}</b> {Math.round(g.conf * 100)}%{g.pred !== g.true && <em>was {g.true}</em>}
                    </figcaption>
                  </figure>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      <div className="card">
        <div className="card-title">Log</div>
        <div className="log" ref={logRef}>
          {run.logs
            .filter((l) => l.level !== 'debug')
            .map((l, i) => (
              <div key={i} className={`log-line ${l.level}`}>
                <span>{new Date(l.t * 1000).toLocaleTimeString()}</span>
                {l.msg}
              </div>
            ))}
        </div>
      </div>
    </div>
  )
}

function RunHistory({ runs, selected, onSelect, onDelete }: { runs: RunSummary[]; selected: string | null; onSelect: (id: string) => void; onDelete: (id: string) => void }) {
  if (!runs.length) return null
  return (
    <div className="card">
      <div className="card-title">Training runs</div>
      <table className="runs">
        <thead>
          <tr>
            <th>Started</th>
            <th>Status</th>
            <th>Dataset</th>
            <th>Epochs</th>
            <th>Best</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {runs.map((r) => (
            <tr key={r.id} className={r.id === selected ? 'active' : ''} onClick={() => onSelect(r.id)}>
              <td>{new Date(r.created * 1000).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })}</td>
              <td>
                <span className={`dot-status ${r.status}`} />
                {r.status}
              </td>
              <td>{r.dataset_name ?? r.dataset?.id}</td>
              <td>
                {r.epoch}/{r.epochs}
              </td>
              <td>
                {r.best?.val_ppl !== undefined
                  ? `perplexity ${r.best.val_ppl.toFixed(2)}`
                  : r.best?.val_acc !== undefined
                  ? `${(r.best.val_acc * 100).toFixed(1)}%`
                  : r.best?.val_loss !== undefined
                    ? `loss ${r.best.val_loss.toFixed(4)}`
                    : '—'}
              </td>
              <td>
                <button
                  className="icon-btn"
                  title="Delete run"
                  onClick={(e) => {
                    e.stopPropagation()
                    onDelete(r.id)
                  }}
                >
                  ✕
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function TrainView() {
  const project = useStore((s) => s.project)
  const info = useStore((s) => s.datasetInfo)
  const analysis = useStore((s) => s.analysis)
  const nodes = useStore((s) => s.nodes)
  const edges = useStore((s) => s.edges)
  const { setTab, notify, updateParams } = useStore.getState()
  const [picker, setPicker] = useState(false)
  const [runs, setRuns] = useState<RunSummary[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [starting, setStarting] = useState(false)
  const run = useRun(selected)

  const refresh = async () => {
    if (!project) return
    const list = await api.runs(project.id)
    setRuns(list)
    return list
  }
  useEffect(() => {
    refresh().then((l) => l && !selected && l[0] && setSelected(l[0].id))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project?.id])
  useEffect(() => {
    if (run && !ACTIVE.has(run.status)) refresh()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run?.status])

  if (!project) return null
  const running = !!run && ACTIVE.has(run.status)
  const ds = project.dataset

  const expected = info?.output_shape
  const actual = analysis?.output_shape
  const mismatch = !!(expected && actual && JSON.stringify(expected) !== JSON.stringify(actual))
  const fixable = mismatch ? outputLinear(nodes, edges) : null
  const modelOk = !!analysis?.ok

  const start = async () => {
    if (!ds) return
    setStarting(true)
    try {
      const s = useStore.getState()
      await api.saveProject({ id: project.id, graph: s.graph(), dataset: ds, training: project.training })
      const r = await api.startRun(project.id, s.graph(), ds, project.training)
      setSelected(r.id)
      refresh()
    } catch (e) {
      notify((e as Error).message, 'error')
    } finally {
      setStarting(false)
    }
  }

  return (
    <div className="train">
      <aside className="train-side">
        <div className="side-section">
          <div className="section-title">1 · Data</div>
          {ds && info ? (
            <div className="card ds-current">
              <div>
                <div className="ds-name">{info.name}</div>
                <div className="muted small">
                  {info.task === 'next_token'
                    ? info.tokenizer
                      ? `language model · ${fmtNum(info.characters ?? 0)} characters of text, split into ${info.tokenizer}'s ${fmtNum(info.vocab_size ?? 0)} word pieces`
                      : `language model · ${info.vocab_size} different characters · ${fmtNum(info.characters ?? 0)} characters of text`
                    : info.kind === 'sentences'
                      ? `sentences → ${info.output_shape[0]} classes · split into ${info.tokenizer ? `${info.tokenizer}'s word pieces` : 'characters'}`
                      : `${info.task} · input ${fmtShape(info.input_shape)} → ${info.task === 'classification' ? `${info.output_shape[0]} classes` : 'a number'}`}
                </div>
              </div>
              <button className="btn small ghost" onClick={() => setPicker(true)} disabled={running}>
                Change
              </button>
            </div>
          ) : (
            <button className="btn primary full big" onClick={() => setPicker(true)}>
              Choose a dataset
            </button>
          )}
          <CsvOptions />
          {ds?.prepare && info?.kind === 'image' && (
            <div className="callout info">
              Pictures are resized to {ds.prepare.size}×{ds.prepare.size} and their colors adjusted the way the downloaded model saw its own
              training photos.
            </div>
          )}
          {ds && (info?.kind === 'text' || info?.kind === 'sentences') && (
            <div className="card">
              <Field
                label="Context length"
                help={`How many ${info.tokenizer ? 'word pieces' : 'characters'} the model reads at once. Longer remembers more but trains slower.`}
              >
                <select
                  value={ds.context ?? 64}
                  disabled={running}
                  onChange={(e) => useStore.getState().setDataset({ ...ds, context: parseInt(e.target.value) })}
                >
                  {[32, 64, 128, 256].map((v) => (
                    <option key={v} value={v}>
                      {v} {info.tokenizer ? 'word pieces' : 'characters'}
                    </option>
                  ))}
                </select>
              </Field>
            </div>
          )}
          {ds?.id.startsWith('images:') && !ds.prepare && (
            <div className="card">
              <Field label="Image size" help="Images are resized to a square of this size">
                <select value={ds.image_size ?? 64} onChange={(e) => useStore.getState().setDataset({ ...ds, image_size: parseInt(e.target.value) })}>
                  {[32, 48, 64, 96, 128].map((v) => (
                    <option key={v} value={v}>
                      {v}×{v}
                    </option>
                  ))}
                </select>
              </Field>
            </div>
          )}
        </div>

        <div className="side-section">
          <div className="section-title">2 · Model</div>
          <div className={`card model-check ${modelOk ? 'ok' : 'bad'}`}>
            <div>
              <b>{modelOk ? 'Ready' : 'Needs fixing'}</b>
              <div className="muted small">
                {analysis ? `${fmtNum(analysis.total_params)} parameters · output ${fmtShape(actual)}` : 'Checking…'}
              </div>
            </div>
            <button className="btn small ghost" onClick={() => setTab('build')}>
              Edit
            </button>
          </div>
          {mismatch && (
            <div className="callout warn">
              The model outputs {fmtShape(actual)} but {info?.name} needs {fmtShape(expected)}.
              {fixable && (
                <button className="btn small" onClick={() => updateParams(fixable.id, { out_features: expected![expected!.length - 1] })}>
                  Fix automatically
                </button>
              )}
            </div>
          )}
        </div>

        <div className="side-section">
          <div className="section-title">3 · Training</div>
          <Settings running={running} />
        </div>

        <div className="side-actions">
          {running ? (
            <button className="btn danger full big" onClick={() => api.stopRun(run!.id)}>
              Stop training
            </button>
          ) : (
            <button className="btn primary full big" disabled={!ds || !modelOk || starting} onClick={start}>
              {starting ? <Spinner /> : '▶'} Train model
            </button>
          )}
          {!ds && <div className="muted small center">Pick a dataset to start</div>}
          {ds && !modelOk && <div className="muted small center">Fix the model on the Build tab first</div>}
        </div>
      </aside>

      <main className="train-main">
        {run ? (
          <RunPanel run={run} />
        ) : (
          <Empty title="No training runs yet">
            Pick a dataset, check the settings and press <b>Train model</b>. Loss curves and accuracy appear here live.
          </Empty>
        )}
        <RunHistory
          runs={runs.map((r) => (run && r.id === run.id ? { ...r, status: run.status, epoch: run.epoch, best: run.best } : r))}
          selected={selected}
          onSelect={setSelected}
          onDelete={async (id) => {
            await api.deleteRun(id)
            if (id === selected) setSelected(null)
            refresh()
          }}
        />
      </main>
      {picker && <DatasetPicker onClose={() => setPicker(false)} />}
    </div>
  )
}
