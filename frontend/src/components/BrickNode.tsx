import { memo, useMemo } from 'react'
import { Handle, Position, type NodeProps } from '@xyflow/react'
import { CATEGORY_COLORS, fmtNum, fmtShape, useStore, type BrickNode as BrickNodeT } from '../store'
import type { Backprop, BackpropNode, Preview } from '../api'
import { Thumb, WhyPixels, numbersViz } from './viz'

type Step = { stage: number; sub: number; data: Extract<Backprop, { can: true }> }

/** One learning step, slowly: what this brick shows at the current stage. */
function stepLook(id: string, isOutput: boolean, step: Step | null) {
  if (!step) return { show: null, glow: '', delay: 0 }
  const { stage, sub, data } = step
  const k = data.order.indexOf(id)
  const reached = (stage === 1 && (k === 0 || isOutput)) || (stage === 2 && (isOutput || (k >= 0 && k <= sub)))
  if (stage === 0) return { show: null, glow: 'fwd-anim', delay: isOutput ? data.order.length : k >= 0 ? data.order.length - 1 - k : 0 }
  if (stage === 1 || stage === 2)
    return { show: reached ? ('push' as const) : null, glow: (stage === 1 ? k === 0 || isOutput : k === sub) ? 'step-back' : '', delay: 0 }
  if (stage === 3) return { show: data.nodes[id]?.weights ? ('weights' as const) : null, glow: data.nodes[id]?.weights ? 'step-back' : '', delay: 0 }
  return { show: null, glow: 'fwd-anim', delay: isOutput ? data.order.length : k >= 0 ? data.order.length - 1 - k : 0 }
}

function StepThumb({ e, kind, isOutput, answer, example }: {
  e: BackpropNode | undefined
  kind: 'push' | 'weights'
  isOutput: boolean
  answer: Extract<Backprop, { can: true }>['answer']
  example: Preview['example'] | undefined
}) {
  if (kind === 'weights') {
    const w = e?.weights
    if (!w) return null
    const pctTxt = w.relative >= 0.0005 ? `${(w.relative * 100).toFixed(2)}%` : '<0.05%'
    return (
      <div className="step-thumb">
        {w.viz && <Thumb node={{ viz: w.viz }} isInput={false} />}
        <span className="step-chip" title="How much its weights change in this step, compared with their size">
          weights ±{pctTxt}
        </span>
      </div>
    )
  }
  if (isOutput)
    return answer.kind === 'classes' ? (
      <div className="step-thumb push">
        <Thumb node={{ viz: numbersViz(answer.push, answer.labels.length <= 12 ? answer.labels : undefined) }} isInput={false} />
        <span className="step-chip">push</span>
      </div>
    ) : (
      <div className="step-thumb push">
        <span className="step-chip">push</span>
      </div>
    )
  if (e?.input_push)
    return (
      <div className="step-thumb push">
        {e.input_push.kind === 'pixels' ? (
          <WhyPixels why={e.input_push} img={example?.kind === 'image' ? example : null} size={52} />
        ) : (
          <Thumb node={{ viz: e.input_push.viz }} isInput={false} />
        )}
        <span className="step-chip">push</span>
      </div>
    )
  if (!e?.push) return null
  return (
    <div className="step-thumb push">
      <Thumb node={{ viz: e.push }} isInput={false} />
      <span className="step-chip">should change</span>
    </div>
  )
}

function summary(type: string, p: Record<string, unknown>): string {
  switch (type) {
    case 'Input':
      return `${fmtShape(p.shape as number[])}${p.dtype === 'long' ? ' · tokens' : ''}`
    case 'Linear':
      return `${p.out_features} units`
    case 'Conv2d':
    case 'Conv1d':
      return `${p.out_channels} filters · ${p.kernel_size}${type === 'Conv2d' ? `×${p.kernel_size}` : ''}${Number(p.stride) > 1 ? ` · stride ${p.stride}` : ''}${Number(p.groups ?? 1) > 1 ? (Number(p.groups) === Number(p.out_channels) ? ' · one per map' : ` · ${p.groups} groups`) : ''}`
    case 'ConvTranspose2d':
      return `${p.out_channels} filters · ×${p.stride}`
    case 'MaxPool2d':
    case 'AvgPool2d':
      return `${p.kernel_size}×${p.kernel_size}`
    case 'Dropout':
      return `${Math.round(Number(p.p) * 100)}%`
    case 'Embedding':
      return `${fmtNum(Number(p.num_embeddings))} → ${p.embedding_dim}`
    case 'LSTM':
    case 'GRU':
      return `${p.hidden_size}${Number(p.num_layers) > 1 ? ` × ${p.num_layers}` : ''}${p.bidirectional ? ' · bi' : ''} · ${p.output}`
    case 'SelfAttention':
      return `${p.num_heads} heads${p.causal ? ' · causal' : ''}`
    case 'TransformerBlock':
      return `${p.nhead} heads · ff ${p.dim_feedforward}${p.causal ? ' · causal' : ''}`
    case 'Reshape':
      return fmtShape(p.shape as number[])
    case 'Concat':
      return `dim ${p.dim}`
    case 'LeakyReLU':
      return `slope ${p.negative_slope}`
    case 'SequencePool':
      return String(p.mode)
    case 'Formula':
      return String(p.formula ?? '')
    case 'PositionalEmbedding':
      return `max ${p.max_len}`
    default:
      return ''
  }
}

function BrickNodeView({ id, data, selected }: NodeProps<BrickNodeT>) {
  const spec = useStore((s) => s.specs[data.brick])
  const report = useStore((s) => s.analysis?.nodes[id])
  const color = CATEGORY_COLORS[spec?.category ?? 'Data'] ?? '#888'
  const isInput = data.brick === 'Input'
  const isOutput = data.brick === 'Output'
  const sub = summary(data.brick, data.params)
  const state = report?.error ? 'error' : report?.warning ? 'warning' : ''
  const pre = data.pretrained ? report?.pretrained : null
  const flow = useStore((s) => (s.previewOn && s.tab === 'build' ? s.preview?.nodes[id] : undefined))
  const example = useStore((s) => (isInput ? s.preview?.example : undefined))
  const plane = useStore((s) => (isInput || isOutput ? s.preview?.plane : undefined))
  const stepData = useStore((s) => (s.stepMode?.data?.can && s.previewOn && s.tab === 'build' ? s.stepMode.data : null))
  const stage = useStore((s) => s.stepMode?.stage ?? 0)
  const stepSub = useStore((s) => s.stepMode?.sub ?? 0)
  const step = useMemo<Step | null>(() => (stepData?.can ? { stage, sub: stepSub, data: stepData } : null), [stepData, stage, stepSub])
  const stepEx = useStore((s) => (step && isInput ? s.preview?.example : undefined))
  const look = stepLook(id, isOutput, step)

  return (
    <div
      className={`brick ${selected ? 'selected' : ''} ${state} ${isInput || isOutput ? 'io' : ''} ${look.glow}`}
      style={{ ['--c' as string]: color, ['--d' as string]: look.delay }}
      title={report?.error || report?.warning || spec?.description}
    >
      {!isInput && <Handle type="target" position={Position.Top} className="handle" />}
      <div className="brick-bar" />
      <div className="brick-body">
        <div className="brick-title">
          <span>{spec?.label ?? data.brick}</span>
          {pre && (
            <span
              className={`brick-pre ${pre.state}`}
              title={
                pre.state === 'kept'
                  ? `Starts from what ${pre.from} learned`
                  : `Its size no longer fits what ${pre.from} learned, so it starts fresh from random numbers`
              }
            >
              {pre.state === 'kept' ? 'trained' : 'fresh'}
            </span>
          )}
          {state && <span className={`brick-flag ${state}`}>{state === 'error' ? '!' : '•'}</span>}
        </div>
        {sub && <div className="brick-sub">{sub}</div>}
      </div>
      <div className="brick-side">
        {look.show && step ? (
          <StepThumb e={step.data.nodes[id]} kind={look.show} isOutput={isOutput} answer={step.data.answer} example={stepEx} />
        ) : (
          <>
            {flow && !report?.error && <Thumb node={flow} isInput={isInput} example={example} plane={plane} />}
            <div className="brick-meta">
              {report?.shape && <span className="shape">{fmtShape(report.shape)}</span>}
              {!!report?.params && <span className="pcount">{fmtNum(report.params)}</span>}
            </div>
          </>
        )}
      </div>
      {!isOutput && <Handle type="source" position={Position.Bottom} className="handle" />}
    </div>
  )
}

export default memo(BrickNodeView)
