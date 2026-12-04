import { useEffect, useMemo, useState } from 'react'
import { api, type BackpropAnswer, type LiveInfo, type PlaneInfo, type Preview, type PreviewExample, type PreviewPrediction, type Task } from '../api'
import { graphDiff, useStore, type LearnSpeed } from '../store'
import { blameWord, wayBack } from '../explain'
import { ExampleImage, Legend, PlaneView } from './viz'

/** How fast "Watch it learn" goes: steps per request, and at most one request every `every` ms.
 * Labels are real multipliers of 1× (one step every 70 ms, about 14 a second). Max has no fixed
 * multiplier, so its button shows the speed measured on the current model once it has run. */
const SPEEDS: Record<LearnSpeed, { steps: number; every: number; label: string; title: string }> = {
  slow: { steps: 1, every: 350, label: '0.2×', title: 'About 3 steps a second: see every nudge' },
  normal: { steps: 1, every: 70, label: '1×', title: 'About 14 steps a second' },
  fast: { steps: 60, every: 0, label: 'Max', title: 'As fast as this computer can; the button shows how much faster than 1× that is for this model' },
}
const BASE_RATE = 1000 / SPEEDS.normal.every // steps per second at 1×

const fmtTimes = (x: number) => `${x >= 10 ? Math.round(x) : x.toFixed(1).replace(/\.0$/, '')}×`

/** Keep the live preview in sync with the graph: one example through the model as it is now. */
export function usePreview() {
  const nodes = useStore((s) => s.nodes)
  const edges = useStore((s) => s.edges)
  const dataset = useStore((s) => s.project?.dataset ?? null)
  const on = useStore((s) => s.previewOn)
  const opts = useStore((s) => s.previewOpts)
  const visible = useStore((s) => s.tab === 'build')
  const learning = useStore((s) => s.learning)
  const training = useStore((s) => s.project?.training)
  const raceAt = useStore((s) => s.race?.at ?? 0)
  const sig = useMemo(
    () =>
      JSON.stringify([
        nodes.map((n) => [n.id, n.data.brick, n.data.params, n.data.pretrained ?? null, Math.round(n.position.x / 40)]),
        edges.map((e) => [e.source, e.target]),
        dataset,
        opts,
        training?.lr,
        training?.batch_size,
        training?.optimizer,
        raceAt,
      ]),
    [nodes, edges, dataset, opts, training, raceAt],
  )
  // a different model learns at a different speed: measure Max again
  const modelSig = useMemo(
    () =>
      JSON.stringify([
        nodes.map((n) => [n.id, n.data.brick, n.data.params, n.data.pretrained ?? null]),
        edges.map((e) => [e.source, e.target]),
        dataset,
        raceAt,
      ]),
    [nodes, edges, dataset, raceAt],
  )
  useEffect(() => useStore.setState({ maxTimes: null }), [modelSig])

  useEffect(() => {
    if (!on || !visible || !dataset?.id || !nodes.length || learning) return
    let cancelled = false
    const t = setTimeout(() => {
      useStore.setState({ previewState: { status: 'loading' } })
      fetchPreview(false, () => cancelled)
    }, 220)
    return () => {
      cancelled = true
      clearTimeout(t)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sig, on, visible, learning])

  // watch it learn: train a few steps, show the pictures, repeat
  useEffect(() => {
    if (!learning) return
    if (!on || !visible) {
      useStore.setState({ learning: false })
      return
    }
    let stop = false
    ;(async () => {
      let last = performance.now()
      while (!stop) {
        const speed = useStore.getState().learnSpeed
        const sp = SPEEDS[speed]
        const t0 = performance.now()
        const res = await fetchPreview(false, () => stop, sp.steps)
        if (stop) return
        if (!res?.live?.can_learn) {
          useStore.setState({ learning: false })
          return
        }
        await new Promise((r) => setTimeout(r, Math.max(16, sp.every - (performance.now() - t0))))
        // at Max, measure how many times faster than 1× this model really learns
        const now = performance.now()
        if (speed === 'fast' && res.live.trained > 0) {
          const times = res.live.trained / ((now - last) / 1000) / BASE_RATE
          const prev = useStore.getState().maxTimes
          useStore.setState({ maxTimes: prev ? prev * 0.8 + times * 0.2 : times })
        }
        last = now
      }
    })()
    return () => {
      stop = true
    }
  }, [learning, on, visible])
}

async function fetchPreview(download: boolean, cancelled: () => boolean = () => false, steps = 0): Promise<Preview | null> {
  const s = useStore.getState()
  const dataset = s.project?.dataset
  if (!dataset?.id) return null
  try {
    const res = await api.live(s.liveSession, s.graph(), dataset, s.previewOpts, steps, s.project?.training, download, s.race?.graph ?? null)
    if (cancelled()) return null
    if ('needs_download' in res) {
      useStore.setState({ preview: null, previewState: { status: 'download', message: res.message } })
      return null
    }
    useStore.setState({ preview: res, previewState: { status: 'idle' } })
    return res
  } catch (e) {
    if (!cancelled()) useStore.setState({ previewState: { status: 'error', message: (e as Error).message } })
    return null
  }
}

/** Accuracy (or, for numbers, the error) on held-out examples, step by step. */
function LearnCurve({ live, other }: { live: LiveInfo; other?: LiveInfo }) {
  const clean = (l: LiveInfo) => l.history.filter((p) => (p.acc ?? p.loss) !== null)
  const pts = clean(live)
  const opts = other ? clean(other) : []
  if (pts.length < 2) return null
  const useAcc = pts[0].acc !== null
  const val = (p: (typeof pts)[number]) => (useAcc ? (p.acc as number) : (p.loss as number))
  const W = 226
  const H = other ? 52 : 38
  const last = Math.max(pts[pts.length - 1].step, opts.length ? opts[opts.length - 1].step : 0) || 1
  const hi = useAcc ? 1 : Math.max(...pts.map(val), ...opts.map(val)) || 1
  const X = (s: number) => 2 + (s / last) * (W - 4)
  const Y = (v: number) => H - 2 - (v / hi) * (H - 4)
  const line = (ps: typeof pts) => ps.map((p) => `${X(p.step)},${Y(val(p))}`).join(' ')
  return (
    <svg width="100%" height={H} viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="learn-curve">
      {useAcc && live.chance !== null && <line x1={0} x2={W} y1={Y(live.chance)} y2={Y(live.chance)} className="chance" />}
      {opts.length > 1 && <polyline points={line(opts)} className="race-a" />}
      <polyline points={line(pts)} />
    </svg>
  )
}

const score = (l: LiveInfo) => {
  const p = l.history[l.history.length - 1]
  if (!p) return '—'
  if (p.acc !== null) return `${Math.round(p.acc * 100)}%`
  return p.loss !== null ? `error ${p.loss.toFixed(3)}` : 'blew up'
}

function guessText(p: PreviewPrediction | null | undefined): string | null {
  if (!p) return null
  if (p.kind === 'probs') {
    const top = p.probs.indexOf(Math.max(...p.probs))
    return `${p.labels[top]} (${Math.round(p.probs[top] * 100)}%)`
  }
  if (p.kind === 'next') return `"${p.top[0]?.char ?? ''}" next`
  if (p.kind === 'value') return p.predicted[0]?.toFixed(2) ?? null
  if (p.kind === 'own') return `${p.top[0]?.label} (${Math.round((p.top[0]?.p ?? 0) * 100)}%)`
  return null
}

/** "ResNet-18" or "ResNet-18 and GPT-2 small": where the bricks' starting numbers come from. */
const fromModels = (p: Preview['pretrained']) => (p ? p.models.join(' and ') : '')

/** Race: the pinned model A against yours (B), same start, same batches. */
function RacePanel({ live, preview }: { live: LiveInfo; preview: Preview }) {
  const race = useStore((s) => s.race)
  const nodes = useStore((s) => s.nodes)
  const edges = useStore((s) => s.edges)
  const specs = useStore((s) => s.specs)
  const { setRace, setGraph, setLearning } = useStore.getState()
  const diff = useMemo(
    () => (race ? graphDiff(race.graph, useStore.getState().graph(), specs) : []),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [race, nodes, edges, specs],
  )
  if (!race) return null
  const a = preview.race
  const plane = preview.plane
  const aPlane: PlaneInfo | null = plane && a?.plane ? { ...plane, decision: a.plane } : null
  const bPred = Object.values(preview.nodes).find((n) => n.prediction)?.prediction
  return (
    <div className="race">
      <div className="race-head">
        <span>
          <b>Race</b> · A (pinned) vs B (yours)
        </span>
        <button className="icon-btn" title="Stop racing" onClick={() => setRace(false)}>
          ✕
        </button>
      </div>
      <div className="race-diff">
        {diff.length ? (
          <>B is different: {diff.slice(0, 4).join(' · ')}{diff.length > 4 ? ` · +${diff.length - 4} more` : ''}</>
        ) : (
          <>Nothing differs yet: change something in your model (remove a brick, change a size), then press play.</>
        )}
      </div>
      {a && (
        <div className="race-scores">
          <span className="ra">
            <i /> A <b>{score(a.live)}</b>
          </span>
          <span className="rb">
            <i /> B <b>{score(live)}</b>
          </span>
        </div>
      )}
      {a && !a.live.can_learn && <div className="learn-note">A can't learn: {a.live.reason}</div>}
      {aPlane && plane?.decision && (
        <div className="race-planes">
          <div>
            <PlaneView plane={aPlane} size={96} every={2} />
            <span>A</span>
          </div>
          <div>
            <PlaneView plane={plane} size={96} every={2} />
            <span>B</span>
          </div>
        </div>
      )}
      {!plane && a && (guessText(a.prediction) || guessText(bPred)) && (
        <div className="learn-note">
          On this example A says <b>{guessText(a.prediction) ?? '—'}</b>, B says <b>{guessText(bPred) ?? '—'}</b>.
        </div>
      )}
      {diff.length > 0 && (
        <button
          className="linkish"
          title="Put model A back in the editor and stop racing"
          onClick={() => {
            setLearning(false)
            setGraph(race.graph)
            setRace(false)
          }}
        >
          Go back to A
        </button>
      )}
    </div>
  )
}

function LearnPanel({ live, plane, preview }: { live: LiveInfo; plane: boolean; preview: Preview }) {
  const learning = useStore((s) => s.learning)
  const racing = useStore((s) => !!s.race)
  const setRace = useStore((s) => s.setRace)
  const speed = useStore((s) => s.learnSpeed)
  const maxTimes = useStore((s) => s.maxTimes)
  const seed = useStore((s) => s.previewOpts.seed)
  const { setLearning, setLearnSpeed, setPreviewOpts } = useStore.getState()
  const reroll = () => setPreviewOpts({ seed: seed + 1 })
  // the mistakes are listed in the Overview, which shows when no brick is selected
  const showMistakes = () => useStore.setState({ nodes: useStore.getState().nodes.map((n) => (n.selected ? { ...n, selected: false } : n)) })
  const last = live.history[live.history.length - 1]
  const started = live.step > 0
  const pre = preview.pretrained?.kept ? preview.pretrained : null

  if (!live.can_learn)
    return (
      <div className="learn">
        <div className="learn-note">
          {pre ? (
            <>
              It starts from what <b>{fromModels(pre)}</b> learned.
            </>
          ) : (
            <>
              Weights are <b>random</b>.
            </>
          )}{' '}
          It can't learn {pre ? 'this data ' : ''}yet: {live.reason ?? 'fix the bricks marked in red first.'}
        </div>
        {started && (
          <button className="btn small ghost" onClick={reroll}>
            Start over
          </button>
        )}
      </div>
    )

  return (
    <div className="learn">
      <div className="learn-row">
        <button
          className={`btn small ${learning ? '' : 'primary'}`}
          onClick={() => setLearning(!learning)}
          title={learning ? 'Pause learning' : 'Watch it learn: train the model right here and watch every brick change'}
        >
          {learning ? '❚❚ Pause' : started ? '▶ Resume' : '▶ Learn'}
        </button>
        <div className="segmented small" role="group" aria-label="Learning speed">
          {(Object.keys(SPEEDS) as LearnSpeed[]).map((k) => (
            <button key={k} className={k === speed ? 'active' : ''} title={SPEEDS[k].title} onClick={() => setLearnSpeed(k)}>
              {k === 'fast' && maxTimes ? fmtTimes(maxTimes) : SPEEDS[k].label}
            </button>
          ))}
        </div>
      </div>
      {racing && <RacePanel live={live} preview={preview} />}
      {started ? (
        <>
          <LearnCurve live={live} other={racing ? preview.race?.live : undefined} />
          <div className="learn-stats">
            <span>Step {live.step.toLocaleString()}</span>
            {last?.acc !== null && last?.acc !== undefined ? (
              <span>
                right on <b>{Math.round(last.acc * 100)}%</b>
                {live.chance !== null && <> · chance {Math.max(1, Math.round(live.chance * 100))}%</>}
              </span>
            ) : last?.loss !== null && last?.loss !== undefined ? (
              <span>
                error <b>{last.loss.toFixed(3)}</b>
              </span>
            ) : null}
          </div>
          <div className="learn-note">
            {learning
              ? `Each step shows it ${live.batch_size} examples and nudges every weight to make it a little less wrong. Score is on examples it never trains on.`
              : `Paused after seeing ${live.examples_seen.toLocaleString()} examples (${(live.examples_seen / Math.max(1, live.train_size)).toFixed(1)}× the data). ${plane ? 'The squares' : 'The pictures'} now show what it learned: click through examples and bricks. To keep a model and deploy it, train it on the Train tab.`}
          </div>
          {!learning && (
            <div className="learn-row">
              {live.mistakes && live.mistakes.count > 0 && (
                <button className="btn small ghost" onClick={showMistakes} title="List the held-out examples it gets wrong">
                  {live.mistakes.kind === 'wrong'
                    ? `See its ${live.mistakes.count} mistake${live.mistakes.count === 1 ? '' : 's'}`
                    : 'See its biggest misses'}
                </button>
              )}
              <button className="btn small ghost" onClick={reroll} title="Throw away what it learned and start again from new random weights">
                Start over
              </button>
            </div>
          )}
        </>
      ) : learning ? (
        <div className="learn-note">
          Getting ready to learn… The first steps of a big model can take a few seconds while the computer warms up its graphics chip.
        </div>
      ) : pre ? (
        <div className="learn-note">
          {pre.kept} of {pre.bricks} bricks start from what <b>{fromModels(pre)}</b> learned
          {pre.fresh ? `; ${pre.fresh} ${pre.fresh === 1 ? 'starts' : 'start'} fresh` : ''}. Press play to keep training it on this data (fine-tuning) and watch every brick
          change.{' '}
          {pre.fresh > 0 && (
            <button className="linkish" onClick={reroll} title="New random numbers for the bricks that start fresh">
              Re-roll the fresh bricks
            </button>
          )}
        </div>
      ) : (
        <div className="learn-note">
          Weights are <b>random</b>: the model knows nothing yet. Press play to train it right here and watch every brick change.{' '}
          <button className="linkish" onClick={reroll} title="Start from different random weights">
            Re-roll weights
          </button>
        </div>
      )}
      {!racing && (
        <button
          className="linkish race-link"
          onClick={() => setRace(true)}
          title="Pin this model as A, change something, and watch both learn side by side from the same start"
        >
          Race it against a change →
        </button>
      )}
      {!racing && !learning && (
        <button
          className="linkish race-link"
          onClick={() => useStore.getState().startStep()}
          title="Follow one learning step on this example: the guess, the error, the way back through every brick, and the change to every weight"
        >
          One step, slowly →
        </button>
      )}
    </div>
  )
}

// ---------------------------------------------------------------- one learning step, slowly
const STAGES = ['Forward', 'The error', 'The way back', 'The nudge', 'One step later']
const STEP_SIZES: [number, string, string][] = [
  [0.01, 'small', 'A small step (learning rate 0.01): the answer barely moves'],
  [0.03, 'medium', 'A medium step (learning rate 0.03)'],
  [0.1, 'big', 'A big step (learning rate 0.1): it fixes this example faster, and often breaks others'],
]
const pct = (v: number | null | undefined) => (v === null || v === undefined ? '—' : `${Math.round(v * 100)}%`)

/** The Output's answer and its push: the right answer plus the classes it got most wrong. */
function AnswerRows({ a, after }: { a: Extract<BackpropAnswer, { kind: 'classes' }>; after?: Extract<BackpropAnswer, { kind: 'classes' }> }) {
  const order = a.probs.map((p, i) => [p, i] as const).sort((x, y) => y[0] - x[0]).map(([, i]) => i)
  const rows = [a.right, ...order.filter((i) => i !== a.right)].slice(0, 4)
  return (
    <div className="step-rows">
      {rows.map((i) => (
        <div key={i} className={`step-row ${i === a.right ? 'right' : ''}`}>
          <span className="n" title={a.labels[i]}>
            {a.labels[i]}
            {i === a.right ? ' ✓' : ''}
          </span>
          <span className="t">
            <span className="f" style={{ width: `${(after ?? a).probs[i] * 100}%` }} />
            {after && <span className="g" style={{ left: `calc(${a.probs[i] * 100}% - 1px)` }} />}
          </span>
          <span className={`v ${after ? '' : a.push[i] >= 0 ? 'up' : 'down'}`}>
            {after ? `${pct(a.probs[i])}→${pct(after.probs[i])}` : `${a.push[i] >= 0 ? '▲' : '▼'} ${Math.abs(a.push[i]).toFixed(2)}`}
          </span>
        </div>
      ))}
    </div>
  )
}

function StepPanel() {
  const m = useStore((s) => s.stepMode)!
  const nodes = useStore((s) => s.nodes)
  const edges = useStore((s) => s.edges)
  const specs = useStore((s) => s.specs)
  const info = useStore((s) => s.datasetInfo)
  const opts = useStore((s) => s.previewOpts)
  const { goStep, exitStep, startStep, setStepLr, setPreviewOpts } = useStore.getState()
  const d = m.data && m.data.can ? m.data : null
  const unit = info?.tokenizer ? 'word piece' : 'character'

  // a changed model ends the step; another example starts it over
  const modelSig = useMemo(
    () => JSON.stringify([nodes.map((n) => [n.id, n.data.brick, n.data.params, n.data.pretrained ?? null]), edges.map((e) => [e.source, e.target])]),
    [nodes, edges],
  )
  const [startSig] = useState(modelSig)
  const [startOpts] = useState(JSON.stringify(opts))
  useEffect(() => {
    if (modelSig !== startSig) exitStep()
  }, [modelSig, startSig, exitStep])
  useEffect(() => {
    if (JSON.stringify(opts) !== startOpts) startStep()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [opts])

  // select the brick being talked about, so the panel on the right shows it
  const focus = !d ? null : m.stage === 1 ? d.output : m.stage === 2 ? d.order[m.sub] : null
  useEffect(() => {
    if (!focus) return
    useStore.setState({ nodes: useStore.getState().nodes.map((n) => (n.selected === (n.id === focus) ? n : { ...n, selected: n.id === focus })) })
  }, [focus])

  const last = d ? d.order.length - 1 : 0
  const next = () => {
    if (!d) return
    if (m.stage === 2 && m.sub < last) goStep(2, m.sub + 1)
    else if (m.stage < 4) goStep(m.stage + 1, 0)
  }
  const back = () => {
    if (m.stage === 2 && m.sub > 0) goStep(2, m.sub - 1)
    else if (m.stage === 3) goStep(2, last)
    else if (m.stage > 0 && m.stage < 4) goStep(m.stage - 1, 0)
  }

  let body: React.ReactNode = null
  if (m.error) body = <div className="callout error">{m.error}</div>
  else if (m.data && !m.data.can) body = <div className="learn-note">{m.data.reason}</div>
  else if (!d) body = <div className="learn-note">Working out the way back…</div>
  else {
    const a = d.answer
    const guess = a.kind === 'classes' ? a.probs.indexOf(Math.max(...a.probs)) : -1
    const maxBlame = Math.max(1e-12, ...Object.values(d.nodes).map((n) => n.blame))
    if (m.stage === 0)
      body = (
        <div className="learn-note">
          The example flows down through every brick, as always.{' '}
          {a.kind === 'classes' ? (
            <>
              The model says <b>{a.labels[guess]}</b>, {pct(a.probs[guess])} sure.{' '}
              {guess === a.right ? 'That is right, but it could be surer.' : <>The right answer is <b>{a.labels[a.right]}</b>.</>}
            </>
          ) : a.kind === 'next' ? (
            <>At every position it guesses the next {unit}: it gives the right one {pct(a.right_p)} on average.</>
          ) : (
            <>
              It says <b>{a.predicted[0]?.toFixed(2)}</b>; the right answer is <b>{a.actual[0]?.toFixed(2)}</b>.
            </>
          )}{' '}
          Next, we work out how wrong that was.
        </div>
      )
    else if (m.stage === 1)
      body = (
        <>
          <div className="learn-note">
            {a.kind === 'classes' ? (
              <>
                The right answer is 100% <b>{a.labels[a.right]}</b>. So: push it <span className="up">up by {a.push[a.right].toFixed(2)}</span>, and every other
                class <span className="down">down</span> by what it got.
              </>
            ) : a.kind === 'next' ? (
              <>
                At each position: push the right next {unit} <span className="up">up</span>, every other one <span className="down">down</span>.
              </>
            ) : (
              <>
                Push the answer <span className={a.actual[0] >= a.predicted[0] ? 'up' : 'down'}>{a.actual[0] >= a.predicted[0] ? 'up' : 'down'}</span> by{' '}
                {Math.abs(a.actual[0] - a.predicted[0]).toFixed(2)}.
              </>
            )}{' '}
            The brick that made the answer gets exactly this push: that is where the way back starts.
          </div>
          {a.kind === 'classes' && <AnswerRows a={a} />}
        </>
      )
    else if (m.stage === 2) {
      const id = d.order[m.sub]
      const node = nodes.find((n) => n.id === id)
      const type = node?.data.brick ?? 'Input'
      const e = d.nodes[id]
      body = (
        <div className="learn-note">
          <b>{specs[type]?.label ?? type}</b> ({m.sub + 1} of {d.order.length} on the way back) · blame reaching it:{' '}
          <b className="blame-word" title={e?.blame.toFixed(4)}>
            {blameWord(e?.blame ?? 0, maxBlame)}
          </b>
          <br />
          {wayBack(type, node?.data.params ?? {}, e, info)}
        </div>
      )
    } else if (m.stage === 3)
      body = (
        <div className="learn-note">
          Now every weight moves by <b>how much its input was on</b> × <b>how much its output was pushed</b> × the step size. The bricks with weights show their
          change: one row per unit, one column per input, <span className="up">orange up</span>, <span className="down">blue down</span>.
          {d.capped && ' The pushes were very big, so this step was scaled down to keep it safe.'}
        </div>
      )
    else {
      const dropped = d.score_before != null && d.score_after != null && d.score_after < d.score_before - 0.04
      body = (
        <>
          <div className="learn-note">
            {d.applied ? (
              <>
                Same example, one step later:{' '}
                {a.kind === 'classes' ? <>{a.labels[a.right]}</> : <>the right next {unit}</>} went from <b>{pct(d.right_before)}</b> to{' '}
                <b>{pct(d.right_after)}</b>. On examples it never trains on: {pct(d.score_before)} → {pct(d.score_after)}.{' '}
                {dropped
                  ? 'That step was too big: fixing one example broke others. Try a smaller one.'
                  : 'Watch it learn takes thousands of these steps, on batches of examples, so the small changes add up.'}
              </>
            ) : (
              'Taking the step…'
            )}
          </div>
          {d.applied && a.kind === 'classes' && d.after?.kind === 'classes' && <AnswerRows a={a} after={d.after} />}
        </>
      )
    }
  }

  return (
    <div className="learn step">
      <div className="step-head">
        <span>
          <b>One step, slowly</b> · {m.stage + 1}/5 {STAGES[m.stage]}
        </span>
        <button className="icon-btn" title="Back to learning" onClick={exitStep}>
          ✕
        </button>
      </div>
      <div className="step-dots">
        {STAGES.map((t, i) => (
          <span key={t} className={i === m.stage ? 'on' : i < m.stage ? 'done' : ''} title={t} />
        ))}
      </div>
      {body}
      <div className="learn-row">
        {m.stage < 4 ? (
          <>
            <button className="btn small ghost" onClick={back} disabled={m.stage === 0 || m.busy}>
              ◀ Back
            </button>
            <button className="btn small primary" onClick={next} disabled={!d || m.busy}>
              {m.stage === 3 ? 'Take the step ▶' : 'Next ▶'}
            </button>
          </>
        ) : (
          <>
            <button className="btn small primary" onClick={() => startStep()} disabled={m.busy} title="Another step on the same example">
              Again
            </button>
            <button
              className="btn small ghost"
              onClick={() => setPreviewOpts({ index: (opts.index + 1) % Math.max(1, useStore.getState().preview?.count ?? 1), text: null })}
              disabled={m.busy}
            >
              Next example
            </button>
          </>
        )}
      </div>
      <div className="learn-row step-size" title="How big the step is (the learning rate)">
        <span>Step</span>
        <div className="segmented small" role="group" aria-label="Step size">
          {STEP_SIZES.map(([lr, label, title]) => (
            <button key={lr} className={m.lr === lr ? 'active' : ''} title={title} onClick={() => setStepLr(lr)} disabled={m.busy}>
              {label}
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}

function TypedText({ text, context }: { text: string; context?: number }) {
  const setOpts = useStore((s) => s.setPreviewOpts)
  const [draft, setDraft] = useState(text)
  useEffect(() => {
    const t = setTimeout(() => setOpts({ text: draft }), 300)
    return () => clearTimeout(t)
  }, [draft, setOpts])
  return (
    <textarea
      className="ec-text"
      autoFocus
      rows={3}
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      placeholder="Type something for the model to read…"
      onFocus={(e) => e.currentTarget.setSelectionRange(draft.length, draft.length)}
      maxLength={context}
    />
  )
}

function ExampleBody({ ex, task, typed, context, prompt, unit }: {
  ex: PreviewExample
  task: Task
  typed: boolean
  context?: number
  prompt?: string | null
  unit: string
}) {
  const setOpts = useStore((s) => s.setPreviewOpts)
  const typedText = useStore((s) => s.previewOpts.text)
  const one = unit === 'word pieces' ? 'word piece' : 'character'
  if (ex.kind === 'sentence') {
    return (
      <div className="ec-body col">
        {typed ? <TypedText text={typedText ?? ''} context={400} /> : <pre className="ec-text">{ex.text}</pre>}
        {!typed && ex.label && (
          <div className="ec-answer">
            <span>Right answer</span>
            <b>{ex.label}</b>
          </div>
        )}
        <span className="ec-note">
          {typed
            ? `The model reads your sentence (up to ${context ?? '…'} ${unit}) and sorts it.`
            : `The model reads the sentence, split into ${unit}, and sorts it.`}
        </span>
        <button className="btn small ghost ec-type" onClick={() => setOpts({ text: typed ? null : prompt ?? '' })}>
          {typed ? 'Use a dataset example' : 'Type your own sentence'}
        </button>
      </div>
    )
  }
  if (ex.kind === 'text') {
    return (
      <div className="ec-body col">
        {typed ? (
          <TypedText text={typedText ?? ''} context={context} />
        ) : (
          <pre className="ec-text">{(ex.text ?? '').replace(/\n/g, '↵')}</pre>
        )}
        <span className="ec-note">
          {typed
            ? `The model reads your text (up to ${context ?? '…'} ${unit}) and, after every ${one}, guesses the next one.`
            : `The model reads these ${context ?? ex.text?.length} ${unit} and, after every ${one}, guesses the next one.`}
        </span>
        <button className="btn small ghost ec-type" onClick={() => setOpts({ text: typed ? null : prompt ?? '' })}>
          {typed ? 'Use a dataset example' : 'Type your own text'}
        </button>
      </div>
    )
  }
  const answer =
    task === 'classification' ? ex.label : task === 'regression' ? (Array.isArray(ex.target_value) ? ex.target_value.join(', ') : ex.target_value) : null
  return (
    <div className="ec-body">
      {ex.kind === 'image' && <ExampleImage ex={ex} size={64} />}
      {ex.kind === 'point' && ex.values && (
        <div className="ec-point mono">
          x = {ex.values[0].toFixed(2)}
          <br />y = {ex.values[1].toFixed(2)}
        </div>
      )}
      {ex.kind === 'series' && ex.values && <SeriesWithTarget values={ex.values} target={Number(ex.target_value)} />}
      {ex.kind === 'tabular' && ex.fields && (
        <div className="ec-fields">
          {ex.fields.slice(0, 6).map((f) => (
            <div key={f.name}>
              <span>{f.name}</span>
              <b>{String(f.value)}</b>
            </div>
          ))}
          {ex.fields.length > 6 && <div className="muted">+ {ex.fields.length - 6} more columns</div>}
        </div>
      )}
      {answer !== null && answer !== undefined && (
        <div className="ec-answer">
          <span>{task === 'classification' ? 'Right answer' : 'Next value'}</span>
          <b>{String(answer)}</b>
        </div>
      )}
    </div>
  )
}

function SeriesWithTarget({ values, target }: { values: number[]; target: number }) {
  const all = [...values, target]
  const lo = Math.min(...all)
  const hi = Math.max(...all)
  const W = 150
  const H = 54
  const X = (i: number) => (i / (all.length - 1)) * (W - 8) + 4
  const Y = (v: number) => H - 4 - ((v - lo) / (hi - lo || 1)) * (H - 8)
  return (
    <svg width={W} height={H} className="spark">
      <polyline points={values.map((v, i) => `${X(i)},${Y(v)}`).join(' ')} />
      <circle cx={X(all.length - 1)} cy={Y(target)} r={3.5} className="spark-target" />
    </svg>
  )
}

/** Floating card on the canvas: which example is flowing through, and how to change it. */
export default function ExampleCard() {
  const on = useStore((s) => s.previewOn)
  const preview = useStore((s) => s.preview)
  const state = useStore((s) => s.previewState)
  const info = useStore((s) => s.datasetInfo)
  const opts = useStore((s) => s.previewOpts)
  const stepOn = useStore((s) => !!s.stepMode)
  const { setPreviewOn, setPreviewOpts, setTab } = useStore.getState()

  if (!on)
    return (
      <button className="flow-pill" onClick={() => setPreviewOn(true)}>
        <span className="live-dot" /> Show data flow
      </button>
    )

  const count = preview?.count ?? 0
  const go = (index: number) => setPreviewOpts({ index: ((index % count) + count) % count, text: null })

  return (
    <div className="example-card">
      <div className="ec-head">
        <div>
          <div className="ec-title">Data flow</div>
          <div className="ec-sub">{info ? `One example from ${info.name}` : 'No dataset yet'}</div>
        </div>
        <button className="icon-btn" title="Hide the data flow" onClick={() => setPreviewOn(false)}>
          ✕
        </button>
      </div>

      {!info ? (
        <div className="ec-body col">
          <span className="muted small">Pick a dataset to watch a real example flow through your model, brick by brick.</span>
          <button className="btn small" onClick={() => setTab('train')}>
            Choose a dataset →
          </button>
        </div>
      ) : state.status === 'download' ? (
        <div className="ec-body col">
          <span className="muted small">{state.message}</span>
          <button
            className="btn small"
            onClick={() => {
              useStore.setState({ previewState: { status: 'loading', message: 'Downloading…' } })
              fetchPreview(true)
            }}
          >
            Download it now
          </button>
        </div>
      ) : state.status === 'error' ? (
        <div className="callout error">{state.message}</div>
      ) : !preview ? (
        <div className="ec-body muted small">{state.message ?? 'Loading an example…'}</div>
      ) : (
        <>
          <ExampleBody
            ex={preview.example}
            task={preview.task}
            typed={opts.text !== null}
            context={info.context}
            prompt={preview.prompt}
            unit={preview.tokens ?? 'characters'}
          />
          {opts.text === null && (
            <div className="ec-nav">
              <button className="icon-btn" onClick={() => go(preview.index - 1)} title="Previous example">
                ‹
              </button>
              <span>
                Example {(preview.index + 1).toLocaleString()} of {count.toLocaleString()}
              </span>
              <button className="icon-btn" onClick={() => go(preview.index + 1)} title="Next example">
                ›
              </button>
              <button className="btn small ghost" onClick={() => go(Math.floor(Math.random() * count))}>
                Random
              </button>
            </div>
          )}
          {stepOn ? <StepPanel /> : preview.live && <LearnPanel live={preview.live} plane={!!preview.plane} preview={preview} />}
          <Legend />
          <div className="ec-hint">
            {preview.plane
              ? 'Each little square is the whole plane: its color is what one unit outputs at every spot. Click a brick to see more.'
              : 'Each brick shows what it did to this example. Click a brick to see why, or the Output to see what drove its guess.'}
          </div>
        </>
      )}
    </div>
  )
}
