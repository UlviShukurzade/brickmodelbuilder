import { useEffect, useState } from 'react'
import { useShallow } from 'zustand/react/shallow'
import type { LearnedViz, MistakeThumb, ParamSpec, PreviewExample, WhyViz } from '../api'
import { api } from '../api'
import { CATEGORY_COLORS, fmtNum, fmtShape, outputLinear, useStore, type BrickNode } from '../store'
import { CopyBlock, Modal } from './ui'
import { EXPLAIN, blameWord, plainChange, plainShape, planeHint, wayBack } from '../explain'
import {
  AttentionView,
  ClassLegend,
  EmbeddingMap,
  ExampleThumb,
  FiltersView,
  LargeViz,
  PatchAttention,
  PlaneMaps,
  PlaneView,
  PredictionView,
  CurveView,
  statsLine,
  WhyPixels,
  WhyView,
} from './viz'

function NumberInput({ value, spec, onCommit }: { value: unknown; spec: ParamSpec; onCommit: (v: number) => void }) {
  const [draft, setDraft] = useState(String(value ?? ''))
  useEffect(() => setDraft(String(value ?? '')), [value])
  const parse = (s: string) => (spec.kind === 'int' ? parseInt(s, 10) : parseFloat(s))
  const valid = (v: number) =>
    Number.isFinite(v) && (spec.min == null || v >= spec.min) && (spec.max == null || v <= spec.max)
  return (
    <input
      type="number"
      className={valid(parse(draft)) ? '' : 'invalid'}
      value={draft}
      step={spec.kind === 'int' ? 1 : 'any'}
      min={spec.min ?? undefined}
      max={spec.max ?? undefined}
      onChange={(e) => {
        setDraft(e.target.value)
        const v = parse(e.target.value)
        if (valid(v)) onCommit(v)
      }}
      onBlur={() => setDraft(String(value ?? ''))}
    />
  )
}

function ShapeInput({ value, onCommit, disabled }: { value: unknown; onCommit: (v: number[]) => void; disabled?: boolean }) {
  const text = Array.isArray(value) ? value.join(', ') : ''
  const [draft, setDraft] = useState(text)
  useEffect(() => setDraft(text), [text])
  const commit = () => {
    const parts = draft
      .split(/[,x×\s]+/)
      .filter(Boolean)
      .map((s) => parseInt(s, 10))
    if (parts.length && parts.every((n) => Number.isFinite(n) && (n > 0 || n === -1))) onCommit(parts)
    else setDraft(text)
  }
  return (
    <input
      value={draft}
      disabled={disabled}
      placeholder="e.g. 1, 28, 28"
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === 'Enter' && (e.target as HTMLInputElement).blur()}
    />
  )
}

function TextInput({ value, onCommit }: { value: unknown; onCommit: (v: string) => void }) {
  const text = String(value ?? '')
  const [draft, setDraft] = useState(text)
  useEffect(() => setDraft(text), [text])
  return (
    <input
      className="mono"
      value={draft}
      spellCheck={false}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={() => draft !== text && onCommit(draft)}
      onKeyDown={(e) => e.key === 'Enter' && (e.target as HTMLInputElement).blur()}
    />
  )
}

/** Starting points for a Custom activation: one click, then edit. */
const FORMULA_PRESETS: { label: string; formula: string; a?: number; b?: number; title: string }[] = [
  { label: 'ReLU', formula: 'max(x, 0)', title: 'The usual choice: zero below 0, x above' },
  { label: 'Leaky', formula: 'max(x, a*x)', a: 0.1, title: 'A small slope below 0, and the model learns how small (a)' },
  { label: 'Swish', formula: 'x * sigmoid(b*x)', b: 1, title: 'A smooth bend; the model learns how sharp (b)' },
  { label: 'Soft', formula: 'softplus(x)', title: 'A smooth ReLU' },
  { label: 'Wave', formula: 'sin(x)', title: 'Goes up and down forever: does a model learn with it?' },
  { label: 'Square', formula: 'x^2', title: 'Forgets the sign and grows fast: watch what happens' },
]

/** Does the formula use the learned number a (or b)? */
const usesName = (formula: unknown, name: string) => new RegExp(`(^|[^A-Za-z_0-9])${name}([^A-Za-z_0-9(]|$)`).test(String(formula ?? ''))

function ParamField({ node, spec, locked }: { node: BrickNode; spec: ParamSpec; locked?: boolean }) {
  const update = useStore((s) => s.updateParams)
  const value = node.data.params[spec.name] ?? spec.default
  const set = (v: unknown) => update(node.id, { [spec.name]: v })
  let input
  if (spec.kind === 'bool') {
    input = (
      <button className={`toggle ${value ? 'on' : ''}`} onClick={() => set(!value)} role="switch" aria-checked={!!value}>
        <span />
      </button>
    )
  } else if (spec.kind === 'choice') {
    const choices = spec.choices ?? []
    input =
      choices.length <= 3 ? (
        <div className="segmented">
          {choices.map((c) => (
            <button key={c} className={c === value ? 'active' : ''} onClick={() => set(c)} disabled={locked}>
              {c}
            </button>
          ))}
        </div>
      ) : (
        <select value={String(value)} onChange={(e) => set(e.target.value)}>
          {choices.map((c) => (
            <option key={c}>{c}</option>
          ))}
        </select>
      )
  } else if (spec.kind === 'shape') {
    input = <ShapeInput value={value} onCommit={set} disabled={locked} />
  } else if (spec.kind === 'text') {
    input = (
      <>
        <TextInput value={value} onCommit={set} />
        {node.data.brick === 'Formula' && (
          <div className="presets">
            {FORMULA_PRESETS.map((p) => (
              <button
                key={p.label}
                className={`chip ${value === p.formula ? 'on' : ''}`}
                title={`${p.formula}: ${p.title}`}
                onClick={() => update(node.id, { formula: p.formula, ...(p.a !== undefined ? { a: p.a } : {}), ...(p.b !== undefined ? { b: p.b } : {}) })}
              >
                {p.label}
              </button>
            ))}
          </div>
        )}
      </>
    )
  } else {
    input = <NumberInput value={value} spec={spec} onCommit={set} />
  }
  return (
    <div className={`param ${spec.kind === 'bool' ? 'inline' : ''}`}>
      <div className="param-label" title={spec.help}>
        {spec.label}
        {spec.help && <span className="help-dot">?</span>}
      </div>
      {input}
      {spec.help && spec.kind !== 'bool' && <div className="param-help">{spec.help}</div>}
    </div>
  )
}

function WhySection({ why, learned, paused }: { why: WhyViz | null | undefined; learned: boolean; paused?: boolean }) {
  if (!why)
    return paused ? (
      <div className="flow-step why">
        <div className="flow-label">Why this guess?</div>
        <div className="viz-caption">This model is big, so it explains its guess only while learning is paused. Pause to see it.</div>
      </div>
    ) : null
  const example = useStore((s) => s.preview?.example)
  const what =
    why.task === 'regression'
      ? 'its answer'
      : why.task === 'next_token'
        ? `writing "${why.target === '\n' ? '↵' : why.target}" next`
        : `"${why.target}"`
  const parts =
    why.kind === 'pixels' ? 'pixels' : why.kind === 'tokens' ? (why.tokens ? 'word pieces' : 'characters') : why.kind === 'fields' ? 'inputs' : 'time steps'
  return (
    <div className="flow-step why">
      <div className="flow-label">
        Why this guess? <span>what pushed it toward {what}</span>
      </div>
      <WhyView why={why} example={example} />
      <div className="viz-caption">
        <span className="why-key pos" /> {parts} that pushed it toward {what}, <span className="why-key neg" /> {parts} that pushed against it.
        Stronger color, bigger push.{' '}
        {learned
          ? 'If it leans on parts a person would ignore, it may have learned a shortcut.'
          : 'With random weights the pushes are arbitrary: watch them settle onto the parts that matter as it learns.'}
      </div>
    </div>
  )
}

/** Pictures of the brick's own weights: what it has learned (or, with random weights, hasn't yet). */
function LearnedSection({ learned, brick, isLearned, dim }: { learned: LearnedViz; brick: string; isLearned: boolean; dim: number | null }) {
  if (learned.kind === 'deep_filters')
    return (
      <div className="flow">
        <div className="section-title">What it has learned</div>
        <div className="viz-caption">
          These {learned.count} filters look at the maps from the brick before, not at pixels, so their weights don't make readable pictures. Look at
          what comes out instead, below.
        </div>
      </div>
    )
  const later = isLearned ? '' : ' Weights are random, so there is no pattern yet: press ▶ Learn and watch them change.'
  const pieces = learned.kind === 'embedding' && learned.tokens.some((t) => t.length > 1)
  return (
    <div className="flow">
      <div className="section-title">What it has learned</div>
      {learned.kind === 'filters' ? (
        <div className="flow-step">
          <div className="flow-label">
            {brick === 'Linear' ? 'What each unit looks for' : 'Its filters'}{' '}
            <span>
              {learned.shown < learned.count ? `first ${learned.shown} of ${learned.count}` : `all ${learned.count}`}
              {brick !== 'Linear' && `, ${learned.h}×${learned.w} pixels each`}
            </span>
          </div>
          <FiltersView viz={learned} />
          <div className="viz-caption">
            {brick === 'Linear'
              ? 'Each unit has one weight per pixel. Orange pixels push the unit up, blue pull it down: each picture is a template the unit compares the image with.'
              : learned.channels === 3
                ? 'Each filter is a tiny pattern it slides over the image. The color shows which color of pixel it looks for; gray means it does not care.'
                : 'Each filter is a tiny pattern it slides over the image: orange pixels count for the pattern, blue against it.'}
            {later}
          </div>
        </div>
      ) : (
        <div className="flow-step">
          <div className="flow-label">
            {pieces ? `How it sees the ${learned.tokens.length} most used word pieces` : 'How it sees each character'}{' '}
            <span>{dim ? `${dim} numbers each, squeezed to 2-D` : 'squeezed to 2-D'}</span>
          </div>
          <EmbeddingMap viz={learned} />
          <div className="viz-caption">
            {pieces ? 'Word pieces' : 'Characters'} the model treats alike end up close together.{' '}
            {isLearned
              ? pieces
                ? 'Look for groups: punctuation together, little words like "the" and "a" together, names together.'
                : 'Look for groups: vowels together, digits together, punctuation together.'
              : `At random weights they are scattered; as it learns, similar ${pieces ? 'pieces' : 'characters'} drift together.`}{' '}
            This flat view keeps {Math.round(learned.share * 100)}% of the differences.
          </div>
        </div>
      )}
    </div>
  )
}

function NodeInspector({ node }: { node: BrickNode }) {
  const spec = useStore((s) => s.specs[node.data.brick])
  const report = useStore((s) => s.analysis?.nodes[node.id])
  const edges = useStore((s) => s.edges)
  const analysis = useStore((s) => s.analysis)
  const datasetInfo = useStore((s) => s.datasetInfo)
  const deleteNodes = useStore((s) => s.deleteNodes)
  const startFresh = useStore((s) => s.startFresh)
  const preview = useStore((s) => (s.previewOn ? s.preview : null))
  if (!spec) return null
  const brick = node.data.brick
  const sources = edges.filter((e) => e.target === node.id).map((e) => e.source)
  const inShapes = sources.map((id) => analysis?.nodes[id]?.shape)
  const locked = brick === 'Input' && !!datasetInfo
  const ex = EXPLAIN[brick]
  const change = report?.error ? null : plainChange(brick, node.data.params, inShapes, report?.shape, datasetInfo)
  const flow = report?.error ? undefined : preview?.nodes[node.id]
  const inFlow = sources.length === 1 ? preview?.nodes[sources[0]] : undefined
  const inputViz = Object.values(preview?.nodes ?? {}).find((n) => n.viz?.kind === 'tokens')?.viz
  const tokens = inputViz?.kind === 'tokens' ? inputViz.tokens : preview?.example.kind === 'text' ? Array.from(preview.example.text ?? '') : null
  const plane = flow ? preview?.plane : null
  const marker = preview?.example.kind === 'point' ? preview.example.values : null
  const pre = node.data.pretrained ? report?.pretrained : null
  const stepMode = useStore((s) => s.stepMode)
  const bp = stepMode?.data?.can && stepMode.stage >= 1 && stepMode.stage <= 3 ? stepMode.data : null
  const bpe = bp?.nodes[node.id]
  const learned = (preview?.live?.step ?? 0) > 0 || pre?.state === 'kept' || (brick === 'Output' && !!preview?.pretrained?.kept)
  const nodesAll = useStore.getState().nodes
  const typeOf = (id: string) => nodesAll.find((n) => n.id === id)?.data.brick
  const place = sources.some((id) => typeOf(id) === 'Input')
    ? 'first'
    : edges.some((e) => e.source === node.id && typeOf(e.target) === 'Output')
      ? 'last'
      : 'middle'
  const hint = plane && flow?.plane ? planeHint(brick, learned, place) : null
  return (
    <div className="inspector-inner">
      <div className="insp-head" style={{ ['--c' as string]: CATEGORY_COLORS[spec.category] }}>
        <span className="insp-cat">{spec.category}</span>
        <h3>{spec.label}</h3>
        <p>{ex?.what ?? spec.description}</p>
      </div>

      {report?.error && <div className="callout error">{report.error}</div>}
      {report?.warning && <div className="callout warn">{report.warning}</div>}
      {pre && (
        <div className={`callout ${pre.state === 'kept' ? 'info' : 'warn'}`}>
          {pre.state === 'kept' ? (
            <span>
              This brick starts from what <b>{pre.from}</b> learned: {report?.params ? `${report.params.toLocaleString()} numbers ` : ''}
              downloaded with the model. Training here keeps nudging them.
            </span>
          ) : (
            <span>
              Its size no longer fits what <b>{pre.from}</b> learned, so this brick starts fresh from random numbers. Undo the change to
              get the downloaded numbers back.
            </span>
          )}
          {pre.state === 'kept' && (
            <button className="btn small ghost" onClick={() => startFresh(node.id)} title="Forget the downloaded numbers: this brick starts from random ones">
              Start this brick fresh
            </button>
          )}
        </div>
      )}
      {locked && <div className="callout info">Shape comes from the dataset ({datasetInfo?.name}). Change it on the Train tab.</div>}

      {bp && (bpe || brick === 'Output') && (
        <div className="flow">
          <div className="section-title">On the way back</div>
          {brick === 'Output' && bp.answer.kind === 'classes' && (
            <div className="flow-step">
              <div className="flow-label">
                How its answer should change <span>right answer minus what it said</span>
              </div>
              <div className="prob-rows">
                {bp.answer.labels.map((l, i) =>
                  bp.answer.kind === 'classes' && (bp.answer.labels.length <= 12 || i === bp.answer.right || bp.answer.probs[i] > 0.05) ? (
                    <div key={l} className={`prob-row ${i === bp.answer.right ? 'target' : ''}`}>
                      <span className="prob-name">{l}</span>
                      <span className="prob-track">
                        <span className="prob-fill" style={{ width: `${bp.answer.probs[i] * 100}%` }} />
                      </span>
                      <span className={`prob-val ${bp.answer.push[i] >= 0 ? 'push-up' : 'push-down'}`}>
                        {bp.answer.push[i] >= 0 ? '▲' : '▼'}
                        {Math.abs(bp.answer.push[i]).toFixed(2)}
                      </span>
                    </div>
                  ) : null,
                )}
              </div>
              <div className="viz-caption">The right answer should be 100%, the others 0%. This push is where the way back starts.</div>
            </div>
          )}
          {bpe?.push && (
            <div className="flow-step">
              <div className="flow-label">
                How its output should change <span>orange up, blue down</span>
              </div>
              <LargeViz node={{ viz: bpe.push }} />
              <div className="viz-caption">{wayBack(brick, node.data.params, bpe, datasetInfo)}</div>
            </div>
          )}
          {bpe?.input_push && (
            <div className="flow-step">
              <div className="flow-label">
                How the input should change <span>orange up, blue down</span>
              </div>
              {bpe.input_push.kind === 'pixels' ? (
                <WhyPixels why={bpe.input_push} img={preview?.example.kind === 'image' ? preview.example : null} />
              ) : (
                <LargeViz node={{ viz: bpe.input_push.viz }} />
              )}
              <div className="viz-caption">{wayBack('Input', node.data.params, bpe, datasetInfo)}</div>
            </div>
          )}
          {bpe && (
            <div className="shape-flow">
              <div>
                <span className="k">blame</span>
                <code title={bpe.blame.toFixed(5)}>{blameWord(bpe.blame, Math.max(1e-12, ...Object.values(bp.nodes).map((n) => n.blame)))}</code>
              </div>
              {bpe.off !== undefined && (
                <div>
                  <span className="k">passed</span>
                  <code>{Math.round((1 - bpe.off) * 100)}% of its numbers</code>
                </div>
              )}
            </div>
          )}
          {bpe?.weights && (
            <div className="flow-step">
              <div className="flow-label">
                How its weights change{' '}
                <span>
                  by {bpe.weights.relative >= 0.0005 ? `${(bpe.weights.relative * 100).toFixed(2)}%` : 'less than 0.05%'} of their size
                </span>
              </div>
              {bpe.weights.filters && <FiltersView viz={bpe.weights.filters} />}
              {bpe.weights.viz && <LargeViz node={{ viz: bpe.weights.viz }} note={false} />}
              <div className="viz-caption">
                Each weight moves by how much its input was on × how much its output was pushed × the step size ({bp.lr}).
                {bpe.weights.viz && ' Rows are its units (or filters), columns are what each one reads.'}
                {bpe.weights.rows !== undefined && ` Only ${bpe.weights.rows} rows of its table change: the tokens in this example.`}
              </div>
            </div>
          )}
        </div>
      )}

      {ex && (
        <div className="explain">
          <div>
            <span className="k">Why use it</span>
            {ex.why}
          </div>
          {change && (
            <div>
              <span className="k">In your model</span>
              {change}
            </div>
          )}
        </div>
      )}

      {flow?.curve && (
        <div className="flow">
          <div className="section-title">Its curve</div>
          <div className="flow-step">
            <div className="flow-label">
              What it does to any number <span>from {flow.curve.x0} to {flow.curve.x1}</span>
            </div>
            <CurveView c={flow.curve} />
            <div className="viz-caption">
              The dots are this example's {flow.curve.inputs.length} numbers going in: each comes out at the height of the curve. Below, its slope:
              on the way back the push is multiplied by it, so where the slope is 0 nothing learns.
              {flow.curve.learned &&
                ` Learned so far: ${Object.entries(flow.curve.learned)
                  .map(([k, v]) => `${k} = ${v} (started at ${node.data.params[k] ?? 1})`)
                  .join(', ')}.`}
            </div>
          </div>
        </div>
      )}

      {plane && (brick === 'Input' || brick === 'Output' || flow?.plane) && (
        <div className="flow">
          <div className="section-title">Across the whole plane</div>
          {brick === 'Input' ? (
            <div className="flow-step">
              <div className="flow-label">
                The task <span>{plane.points.length} examples</span>
              </div>
              <PlaneView plane={plane} size={240} decision={false} marker={marker} />
              <ClassLegend labels={plane.labels} />
              <div className="viz-caption">Every spot is one possible input (x, y). The model has to learn which color belongs where. The white ring is your example.</div>
            </div>
          ) : brick === 'Output' ? (
            plane.decision ? (
              <div className="flow-step">
                <div className="flow-label">
                  Its guess everywhere <span>{learned ? `after ${preview?.live?.step.toLocaleString()} steps` : 'random weights'}</span>
                </div>
                <PlaneView plane={plane} size={240} marker={marker} />
                <ClassLegend labels={plane.labels} />
                <div className="viz-caption">
                  Each spot is colored by the answer the model would give there; paler means less sure. Dots are real examples: when they sit
                  on their own color, the model gets them right.
                </div>
              </div>
            ) : null
          ) : (
            flow?.plane && (
              <div className="flow-step">
                <div className="flow-label">
                  What each unit does <span>at every spot</span>
                </div>
                <PlaneMaps viz={flow.plane} plane={plane} marker={marker} />
                {hint && (
                  <div className="look">
                    <span className="k">Look for</span>
                    {hint}
                  </div>
                )}
              </div>
            )
          )}
        </div>
      )}

      {flow?.learned && <LearnedSection learned={flow.learned} brick={brick} isLearned={learned} dim={Number(node.data.params.embedding_dim) || null} />}

      {flow && (
        <div className="flow">
          <div className="section-title">Your example</div>
          {flow.attention_map && preview?.example.kind === 'image' ? (
            <div className="flow-step">
              <div className="flow-label">
                Where it looks <span>the class token, over {flow.attention_map.grid * flow.attention_map.grid} squares</span>
              </div>
              <PatchAttention map={flow.attention_map} ex={preview.example} />
              <div className="viz-caption">
                The photo is cut into {flow.attention_map.grid}×{flow.attention_map.grid} squares. Brighter squares are the ones the class
                token, where the answer is read at the end, gathers most from in this block. Each head looks for something different.
              </div>
            </div>
          ) : (
            flow.attention && (
              <div className="flow-step">
                <div className="flow-label">
                  Attention <span>who looks at whom</span>
                </div>
                <AttentionView att={flow.attention} tokens={tokens} />
              </div>
            )
          )}
          {brick !== 'Input' && brick !== 'Output' && inFlow?.viz && (
            <div className="flow-step">
              <div className="flow-label">
                Goes in <span>{plainShape(inShapes[0], { info: datasetInfo })}</span>
              </div>
              <LargeViz node={inFlow} />
            </div>
          )}
          {brick === 'Output' ? (
            flow.prediction ? (
              <>
                <PredictionView pred={flow.prediction} example={preview?.example} />
                <WhySection why={flow.why} learned={learned} paused={preview?.why_paused} />
              </>
            ) : null
          ) : (
            <div className="flow-step">
              <div className="flow-label">
                {brick === 'Input' ? 'As the model sees it' : 'Comes out'}{' '}
                <span>{plainShape(report?.shape, { info: datasetInfo, brick })}</span>
              </div>
              <LargeViz node={flow} />
              {brick === 'Input' && preview?.example.kind === 'image' && (
                <div className="viz-caption">
                  Each pixel is rescaled so a typical pixel is 0: darker than average turns blue, brighter turns orange.
                </div>
              )}
              {brick !== 'Input' && <div className="viz-caption">{statsLine(flow.stats)}</div>}
            </div>
          )}
          {ex?.look && !hint && (
            <div className="look">
              <span className="k">Look for</span>
              {ex.look}
            </div>
          )}
        </div>
      )}

      <div className="shape-flow">
        {node.data.brick !== 'Input' && (
          <div>
            <span className="k">in</span>
            {inShapes.length ? inShapes.map((s, i) => <code key={i}>{fmtShape(s)}</code>) : <em>not connected</em>}
          </div>
        )}
        <div>
          <span className="k">out</span>
          <code>{fmtShape(report?.shape)}</code>
        </div>
        {!!report?.params && (
          <div>
            <span className="k">weights</span>
            <code>{report.params.toLocaleString()}</code>
          </div>
        )}
      </div>

      {spec.params.length > 0 && (
        <div className="params">
          {spec.params
            .filter((p) => brick !== 'Formula' || !['a', 'b'].includes(p.name) || usesName(node.data.params.formula, p.name))
            .map((p) => (
              <ParamField key={p.name} node={node} spec={p} locked={locked} />
            ))}
        </div>
      )}

      {node.data.brick !== 'Input' && node.data.brick !== 'Output' && (
        <button className="btn danger ghost full" onClick={() => deleteNodes([node.id])}>
          Delete brick
        </button>
      )}
    </div>
  )
}

const num = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2))

function MistakeThumbView({ thumb }: { thumb: MistakeThumb }) {
  if (thumb.kind === 'text') return null
  return <ExampleThumb ex={thumb as unknown as PreviewExample} size={36} />
}

/** The held-out examples it gets wrong; click one to send it through the bricks. */
function MistakesSection() {
  const live = useStore((s) => (s.previewOn ? s.preview?.live : undefined))
  const index = useStore((s) => (s.previewOpts.text === null ? s.preview?.index : undefined))
  const downloaded = useStore((s) => !!s.preview?.pretrained?.kept)
  const m = live?.mistakes
  if (!live || !m) return null
  const { setPreviewOpts } = useStore.getState()
  const random = live.step === 0 && !downloaded
  return (
    <>
      <div className="section-title">Where it's wrong</div>
      <div className="mistakes">
        <div className="mistakes-note">
          {m.kind === 'wrong'
            ? m.count === 0
              ? `Gets all ${m.total} held-out examples right.`
              : `Gets ${m.count} of ${m.total} held-out examples wrong${random ? ' (its weights are still random)' : ''}. Most confident mistakes first: click one to follow it through the bricks.`
            : `Typically off by ${num(m.typical)}${random ? ' (its weights are still random)' : ''}. Biggest misses first: click one to follow it through the bricks.`}
        </div>
        <div className="mistake-list">
          {m.items.map((it) => (
            <button
              key={it.index}
              className={`mistake ${it.index === index ? 'active' : ''}`}
              onClick={() => setPreviewOpts({ index: it.index, text: null })}
              title={`Example ${it.index + 1}`}
            >
              <MistakeThumbView thumb={it.thumb} />
              <span className="mk-text">
                {it.thumb.kind === 'text' && it.thumb.text && <span className="mk-what">{it.thumb.text}</span>}
                {m.kind === 'wrong' ? (
                  <span>
                    said <b className="bad">{String(it.guess)}</b> ({Math.round(Number((it as { sure: number }).sure) * 100)}% sure), was{' '}
                    <b className="good">{String(it.answer)}</b>
                  </span>
                ) : (
                  <span>
                    said <b className="bad">{num(Number(it.guess))}</b>, was <b className="good">{num(Number(it.answer))}</b>
                  </span>
                )}
              </span>
            </button>
          ))}
        </div>
      </div>
    </>
  )
}

function ModelSummary() {
  const analysis = useStore((s) => s.analysis)
  const datasetInfo = useStore((s) => s.datasetInfo)
  const nodes = useStore((s) => s.nodes)
  const edges = useStore((s) => s.edges)
  const { autoLayout, updateParams, setTab, notify } = useStore.getState()
  const [code, setCode] = useState<string | null>(null)

  const expected = datasetInfo?.output_shape
  const actual = analysis?.output_shape
  const mismatch = expected && actual && JSON.stringify(expected) !== JSON.stringify(actual)
  const fixable = mismatch ? outputLinear(nodes, edges) : null
  const errors = analysis ? Object.values(analysis.nodes).filter((n) => n.error).length : 0
  const pre = analysis ? Object.values(analysis.nodes).flatMap((n) => (n.pretrained ? [n.pretrained] : [])) : []
  const preFrom = [...new Set(pre.map((p) => p.from))].join(' and ')
  const preKept = pre.filter((p) => p.state === 'kept').length
  const tune = analysis?.fine_tune

  const showCode = async () => {
    try {
      setCode(await api.codegen(useStore.getState().graph()))
    } catch (e) {
      notify((e as Error).message, 'error')
    }
  }

  return (
    <div className="inspector-inner">
      <div className="insp-head plain">
        <span className="insp-cat">Model</span>
        <h3>Overview</h3>
        <p>Click a brick to see what it does, why it's there, and what it did to your example.</p>
      </div>

      <div className={`health ${analysis?.ok ? 'ok' : 'bad'}`}>
        <div className="health-dot" />
        <div>
          <b>{!analysis ? 'Checking…' : analysis.ok ? 'Model is valid' : `${errors + analysis.issues.length} problem${errors + analysis.issues.length === 1 ? '' : 's'}`}</b>
          {analysis && !analysis.ok && (
            <ul>
              {analysis.issues.map((i) => (
                <li key={i}>{i}</li>
              ))}
              {errors > 0 && <li>Bricks with a red outline need attention — click one to see why.</li>}
            </ul>
          )}
        </div>
      </div>

      {pre.length > 0 && (
        <div className="callout info">
          <span>
            Started from <b>{preFrom}</b>, downloaded from Hugging Face. {preKept} brick{preKept === 1 ? '' : 's'} carry what it learned
            {pre.length - preKept === 1
              ? '; 1 starts fresh because its size changed'
              : pre.length > preKept
                ? `; ${pre.length - preKept} start fresh because their size changed`
                : ''}
            . Click a brick marked{' '}
            <span className="brick-pre kept">trained</span> to see what it does.
          </span>
        </div>
      )}

      <div className="kv-grid">
        <div>
          <span>Parameters</span>
          <b>{analysis ? fmtNum(analysis.total_params) : '—'}</b>
        </div>
        <div>
          <span>Bricks</span>
          <b>{nodes.length}</b>
        </div>
        <div>
          <span>Input</span>
          <b>{fmtShape(analysis?.input_shape)}</b>
        </div>
        <div>
          <span>Output</span>
          <b>{fmtShape(actual)}</b>
        </div>
      </div>

      <div className="section-title">Dataset</div>
      {datasetInfo ? (
        <div className="ds-mini">
          <div>
            <b>{datasetInfo.name}</b> · {datasetInfo.task === "next_token" ? "language model" : datasetInfo.task}
          </div>
          <div className="muted">
            expects input {fmtShape(datasetInfo.input_shape)} → output {fmtShape(datasetInfo.output_shape)}
          </div>
          {mismatch && (
            <div className="callout warn">
              {tune ? (
                <span>
                  {tune.model} still answers with its own {tune.labels.toLocaleString()} labels. To teach it this dataset's {tune.classes} classes,
                  give it a fresh last brick with {tune.classes} units. Everything before it keeps what it learned: that is fine-tuning.
                </span>
              ) : (
                <>
                  Output is {fmtShape(actual)} but the dataset needs {fmtShape(expected)}.
                </>
              )}
              {fixable && (
                <button
                  className="btn small"
                  onClick={() => updateParams(fixable.id, { out_features: expected![expected!.length - 1] })}
                >
                  Fix: set last Linear to {expected![expected!.length - 1]} units
                </button>
              )}
            </div>
          )}
        </div>
      ) : (
        <div className="ds-mini">
          <div className="muted">No dataset yet.</div>
          <button className="btn small" onClick={() => setTab('train')}>
            Choose a dataset →
          </button>
        </div>
      )}

      <MistakesSection />

      <div className="section-title">Tools</div>
      <div className="tool-row">
        <button className="btn ghost" onClick={showCode} disabled={!analysis?.input_shape}>
          View as PyTorch
        </button>
        <button className="btn ghost" onClick={autoLayout}>
          Tidy layout
        </button>
      </div>

      <div className="shortcuts">
        <div>
          <kbd>⌘Z</kbd> undo · <kbd>⇧⌘Z</kbd> redo
        </div>
        <div>
          <kbd>⌫</kbd> delete selected · drag from a dot to connect
        </div>
        <div>Add: connect several bricks into one Add to make a skip connection</div>
      </div>

      {code !== null && (
        <Modal title="Your model as PyTorch code" onClose={() => setCode(null)} wide>
          <p className="muted" style={{ marginTop: 0 }}>
            This is exactly what Brick trains. Copy it into any project — no Brick needed.
          </p>
          <CopyBlock text={code} lang="python" />
        </Modal>
      )}
    </div>
  )
}

export default function Inspector() {
  const selected = useStore(useShallow((s) => s.nodes.filter((n) => n.selected)))
  return <aside className="inspector">{selected.length === 1 ? <NodeInspector node={selected[0]} /> : <ModelSummary />}</aside>
}
