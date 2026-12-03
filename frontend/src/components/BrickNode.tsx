import { memo } from 'react'
import { Handle, Position, type NodeProps } from '@xyflow/react'
import { CATEGORY_COLORS, fmtNum, fmtShape, useStore, type BrickNode as BrickNodeT } from '../store'
import { Thumb } from './viz'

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

  return (
    <div
      className={`brick ${selected ? 'selected' : ''} ${state} ${isInput || isOutput ? 'io' : ''}`}
      style={{ ['--c' as string]: color }}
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
        {flow && !report?.error && <Thumb node={flow} isInput={isInput} example={example} plane={plane} />}
        <div className="brick-meta">
          {report?.shape && <span className="shape">{fmtShape(report.shape)}</span>}
          {!!report?.params && <span className="pcount">{fmtNum(report.params)}</span>}
        </div>
      </div>
      {!isOutput && <Handle type="source" position={Position.Bottom} className="handle" />}
    </div>
  )
}

export default memo(BrickNodeView)
