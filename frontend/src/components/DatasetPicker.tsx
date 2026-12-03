import { useEffect, useRef, useState } from 'react'
import { api, type DatasetEntry } from '../api'
import { useStore } from '../store'
import { Modal, Spinner } from './ui'

const KIND_LABEL: Record<string, string> = {
  vector: 'Points',
  image: 'Images',
  tabular: 'Table',
  csv: 'Table',
  images: 'Images',
  text: 'Text',
  sentences: 'Sentences',
}
const TASK_LABEL: Record<string, string> = { next_token: 'writes text' }

function Preview({ d }: { d: DatasetEntry }) {
  if (d.preview === 'scatter') {
    const pts = Array.from({ length: 60 }, (_, i) => {
      const k = i % 3
      const t = (i / 60) * 1
      const th = (k * 2 * Math.PI) / 3 + t * 3.5 * Math.PI
      return [50 + t * 40 * Math.sin(th), 50 + t * 40 * Math.cos(th), k]
    })
    const colors = ['#ff6b6b', '#4ecb71', '#5b8def']
    return (
      <svg viewBox="0 0 100 100" className="ds-preview">
        {pts.map(([x, y, k], i) => (
          <circle key={i} cx={x} cy={y} r={2.2} fill={colors[k]} />
        ))}
      </svg>
    )
  }
  if (d.preview === 'series') {
    const path = Array.from({ length: 50 }, (_, i) => `${i ? 'L' : 'M'}${i * 2},${50 + 30 * Math.sin(i / 4)}`).join('')
    return (
      <svg viewBox="0 0 100 100" className="ds-preview">
        <path d={path} stroke="#f4834a" strokeWidth={2} fill="none" />
      </svg>
    )
  }
  if (d.kind === 'text' || d.kind === 'sentences') {
    const widths = [86, 70, 92, 54, 80, 66, 88, 40]
    return (
      <svg viewBox="0 0 100 100" className="ds-preview">
        {widths.map((w, i) => (
          <rect key={i} x={7} y={10 + i * 10.5} width={w} height={4.5} rx={2.2} fill={i === 0 ? '#f26b3a' : '#8d9bb5'} opacity={i === 0 ? 0.9 : 0.45} />
        ))}
      </svg>
    )
  }
  const glyph = d.kind === 'image' || d.kind === 'images' ? '▦' : d.kind === 'csv' ? '▤' : '◆'
  return <div className="ds-preview glyph">{glyph}</div>
}

export default function DatasetPicker({ onClose }: { onClose: () => void }) {
  const [list, setList] = useState<DatasetEntry[] | null>(null)
  const [busy, setBusy] = useState(false)
  const [drag, setDrag] = useState(false)
  const fileRef = useRef<HTMLInputElement>(null)
  const current = useStore((s) => s.project?.dataset?.id)
  const { setDataset, notify } = useStore.getState()

  const refresh = () => api.datasets().then(setList)
  useEffect(() => {
    refresh()
  }, [])

  const choose = async (d: DatasetEntry) => {
    if (d.id.startsWith('csv:')) {
      const meta = await fetch(`/api/datasets/upload/${d.id.split(':')[1]}`).then((r) => r.json())
      await setDataset({ id: d.id, target: meta.default_target, task: meta.default_task, exclude: [] })
    } else if (d.id.startsWith('images:')) {
      await setDataset({ id: d.id, image_size: 64 })
    } else if (d.kind === 'text') {
      await setDataset({ id: d.id, context: 64 })
    } else {
      await setDataset({ id: d.id })
    }
    onClose()
  }

  const upload = async (file: File) => {
    setBusy(true)
    try {
      const res = await api.upload(file)
      notify(`Uploaded ${file.name}`, 'success')
      await refresh()
      await choose(res as DatasetEntry)
    } catch (e) {
      notify((e as Error).message, 'error')
    } finally {
      setBusy(false)
    }
  }

  const remove = async (d: DatasetEntry) => {
    await api.deleteDataset(d.id)
    if (current === d.id) await setDataset(null)
    refresh()
  }

  const builtins = list?.filter((d) => !d.uploaded) ?? []
  const uploads = list?.filter((d) => d.uploaded) ?? []

  return (
    <Modal title="Choose a dataset" onClose={onClose} wide>
      <div
        className={`dropzone ${drag ? 'drag' : ''}`}
        onDragOver={(e) => {
          e.preventDefault()
          setDrag(true)
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDrag(false)
          const f = e.dataTransfer.files[0]
          if (f) upload(f)
        }}
        onClick={() => fileRef.current?.click()}
      >
        <input
          ref={fileRef}
          type="file"
          accept=".csv,.tsv,.zip,.txt,.md"
          hidden
          onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])}
        />
        {busy ? (
          <>
            <Spinner /> Uploading…
          </>
        ) : (
          <>
            <b>Use your own data</b>
            <span>
              Drop a <code>.csv</code> table (predict any column), a <code>.txt</code> file (teach a model to write like it), or a{' '}
              <code>.zip</code> with one folder of images per class
            </span>
          </>
        )}
      </div>

      {uploads.length > 0 && (
        <>
          <div className="section-title">Your uploads</div>
          <div className="ds-grid">
            {uploads.map((d) => (
              <div key={d.id} className={`ds-card ${current === d.id ? 'active' : ''}`} onClick={() => choose(d)}>
                <Preview d={d} />
                <div className="ds-info">
                  <div className="ds-name">{d.name}</div>
                  <div className="ds-tags">
                    <span>{KIND_LABEL[d.kind] ?? d.kind}</span>
                    <span>{d.size}</span>
                  </div>
                  <div className="ds-desc">{d.description}</div>
                </div>
                <button
                  className="icon-btn ds-del"
                  title="Delete upload"
                  onClick={(e) => {
                    e.stopPropagation()
                    remove(d)
                  }}
                >
                  ✕
                </button>
              </div>
            ))}
          </div>
        </>
      )}

      <div className="section-title">Built-in</div>
      {!list ? (
        <Spinner />
      ) : (
        <div className="ds-grid">
          {builtins.map((d) => (
            <div key={d.id} className={`ds-card ${current === d.id ? 'active' : ''}`} onClick={() => choose(d)}>
              <Preview d={d} />
              <div className="ds-info">
                <div className="ds-name">{d.name}</div>
                <div className="ds-tags">
                  <span>{KIND_LABEL[d.kind] ?? d.kind}</span>
                  <span>{TASK_LABEL[d.task ?? ''] ?? d.task}</span>
                  <span>{d.size}</span>
                  {d.download && !d.downloaded && <span className="dl">downloads on first use</span>}
                </div>
                <div className="ds-desc">{d.description}</div>
              </div>
            </div>
          ))}
        </div>
      )}
    </Modal>
  )
}
