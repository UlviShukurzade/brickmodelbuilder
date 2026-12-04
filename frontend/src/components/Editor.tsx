import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from 'react'
import {
  Background,
  BackgroundVariant,
  Controls,
  MiniMap,
  Panel,
  ReactFlow,
  useReactFlow,
  type IsValidConnection,
  type Edge,
} from '@xyflow/react'
import BrickNode from './BrickNode'
import Inspector from './Inspector'
import ExampleCard, { usePreview } from './ExampleCard'
import { CATEGORY_COLORS, useStore, type BrickNode as BrickNodeT } from '../store'

const nodeTypes = { brick: BrickNode }

function Palette() {
  const catalog = useStore((s) => s.catalog)
  const addBrick = useStore((s) => s.addBrick)
  const nodes = useStore((s) => s.nodes)
  const [q, setQ] = useState('')
  const selected = nodes.find((n) => n.selected)

  const groups = useMemo(() => {
    if (!catalog) return []
    const term = q.trim().toLowerCase()
    return catalog.categories
      .map((cat) => ({
        cat,
        bricks: catalog.bricks.filter(
          (b) =>
            b.category === cat &&
            b.type !== 'Input' &&
            b.type !== 'Output' &&
            (!term || b.label.toLowerCase().includes(term) || b.description.toLowerCase().includes(term)),
        ),
      }))
      .filter((g) => g.bricks.length)
  }, [catalog, q])

  const onDragStart = (e: DragEvent, type: string) => {
    e.dataTransfer.setData('application/brick', type)
    e.dataTransfer.effectAllowed = 'move'
  }

  return (
    <aside className="palette">
      <div className="palette-head">
        <input className="search" placeholder="Search bricks…" value={q} onChange={(e) => setQ(e.target.value)} />
        <div className="palette-hint">
          {selected ? (
            <>
              Click a brick to insert it after <b>{useStore.getState().specs[selected.data.brick]?.label}</b>
            </>
          ) : (
            'Drag onto the canvas, or select a brick then click to insert after it.'
          )}
        </div>
      </div>
      <div className="palette-list">
        {groups.map((g) => (
          <div key={g.cat} className="palette-group">
            <div className="palette-cat">{g.cat}</div>
            {g.bricks.map((b) => (
              <button
                key={b.type}
                className="palette-item"
                draggable
                onDragStart={(e) => onDragStart(e, b.type)}
                onClick={() => addBrick(b.type, undefined, selected?.id ?? null)}
                title={b.description}
                style={{ ['--c' as string]: CATEGORY_COLORS[b.category] }}
              >
                <span className="dot" />
                {b.label}
              </button>
            ))}
          </div>
        ))}
      </div>
    </aside>
  )
}

function Canvas() {
  const nodes = useStore((s) => s.nodes)
  const edges = useStore((s) => s.edges)
  const analysis = useStore((s) => s.analysis)
  const { onNodesChange, onEdgesChange, onConnect, addBrick, checkpoint, undo, redo } = useStore.getState()
  const { screenToFlowPosition, fitView, getZoom, getViewport, setViewport } = useReactFlow()
  const project = useStore((s) => s.project)
  const wrapRef = useRef<HTMLDivElement>(null)
  usePreview()

  // fit the model on screen; tall models are shown from the top at a readable zoom instead
  useEffect(() => {
    const t = setTimeout(async () => {
      await fitView({ padding: 0.15, maxZoom: 1 })
      // the data-flow card covers the top-left corner: nudge the model right when there's room
      const card = useStore.getState().previewOn ? 270 : 0
      if (card && getZoom() >= 0.75 && wrapRef.current) {
        const vp = getViewport()
        const ns = useStore.getState().nodes
        const left = Math.min(...ns.map((n) => n.position.x)) * vp.zoom + vp.x
        if (left < card + 24) setViewport({ ...vp, x: vp.x + Math.min(card + 24 - left, Math.max(0, wrapRef.current.clientWidth - 640 - left)) })
      }
      if (getZoom() < 0.75 && wrapRef.current) {
        const ns = useStore.getState().nodes
        const minX = Math.min(...ns.map((n) => n.position.x))
        const maxX = Math.max(...ns.map((n) => n.position.x)) + 184
        const minY = Math.min(...ns.map((n) => n.position.y))
        const zoom = 0.85
        const card = useStore.getState().previewOn ? 270 : 0
        const w = wrapRef.current.clientWidth - card
        // narrow enough: centered. Wider (a downloaded model laid out in columns): start at its left edge, where the data comes in
        const fits = (maxX - minX + 160) * zoom < w
        const x = fits ? card + w / 2 - ((minX + maxX) / 2) * zoom - 90 * zoom : card + 24 - minX * zoom
        setViewport({ x, y: 40 - minY * zoom, zoom })
      }
    }, 60)
    return () => clearTimeout(t)
  }, [project?.id, fitView, getZoom, getViewport, setViewport])

  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement
      if (target.closest('input, textarea, select, [contenteditable]')) return
      const mod = e.metaKey || e.ctrlKey
      if (mod && e.key.toLowerCase() === 'z') {
        e.preventDefault()
        if (e.shiftKey) redo()
        else undo()
      } else if (mod && e.key.toLowerCase() === 'y') {
        e.preventDefault()
        redo()
      }
    }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [undo, redo])

  const onDrop = useCallback(
    (e: DragEvent) => {
      e.preventDefault()
      const type = e.dataTransfer.getData('application/brick')
      if (!type) return
      const p = screenToFlowPosition({ x: e.clientX, y: e.clientY })
      addBrick(type, { x: p.x - 90, y: p.y - 24 })
    },
    [screenToFlowPosition, addBrick],
  )

  // keyboard delete: heal the chain around a removed brick (a -> x -> b becomes a -> b)
  const onDelete = useCallback(
    ({ nodes: gone, edges: goneEdges }: { nodes: BrickNodeT[]; edges: Edge[] }) => {
      const ids = new Set(gone.map((n) => n.id))
      const add: Edge[] = []
      for (const n of gone) {
        const ins = goneEdges.filter((e) => e.target === n.id && !ids.has(e.source))
        const outs = goneEdges.filter((e) => e.source === n.id && !ids.has(e.target))
        if (ins.length === 1) for (const o of outs) add.push({ id: `e-heal-${ins[0].source}-${o.target}`, source: ins[0].source, target: o.target })
      }
      if (add.length) {
        const cur = useStore.getState().edges
        useStore.setState({ edges: [...cur, ...add.filter((a) => !cur.some((e) => e.source === a.source && e.target === a.target))] })
      }
    },
    [],
  )

  const isValidConnection: IsValidConnection<Edge> = useCallback(
    (c) => {
      if (c.source === c.target) return false
      const tgt = nodes.find((n) => n.id === c.target)
      const spec = tgt && useStore.getState().specs[tgt.data.brick]
      if (!spec) return false
      const existing = edges.filter((e) => e.target === c.target).length
      if (spec.max_inputs >= 0 && existing >= spec.max_inputs) return false
      return !edges.some((e) => e.source === c.source && e.target === c.target)
    },
    [nodes, edges],
  )

  // one learning step, slowly: on the way back, wires glow as thick as the blame flowing back through them
  const step = useStore((s) => (s.stepMode?.data?.can && (s.stepMode.stage === 1 || s.stepMode.stage === 2) ? s.stepMode : null))
  const styledEdges = useMemo(() => {
    const bp = step?.data?.can ? step.data : null
    const reached = new Set(bp ? bp.order.slice(0, step!.stage === 1 ? 1 : step!.sub + 1) : [])
    const max = bp ? Math.max(1e-12, ...Object.values(bp.nodes).map((n) => n.blame)) : 1
    return edges.map((e) => {
      if (bp && reached.has(e.source)) {
        const b = bp.nodes[e.source]?.blame ?? 0
        return { ...e, className: 'edge-blame', style: { strokeWidth: 1.5 + 6 * Math.sqrt(b / max) } }
      }
      return analysis?.nodes[e.target]?.error ? { ...e, className: 'edge-bad' } : e
    })
  }, [edges, analysis, step])

  return (
    <div className="canvas" ref={wrapRef} onDragOver={(e) => e.preventDefault()} onDrop={onDrop}>
      <ReactFlow<BrickNodeT, Edge>
        nodes={nodes}
        edges={styledEdges}
        nodeTypes={nodeTypes}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onConnect={onConnect}
        onNodeDragStart={() => checkpoint()}
        onDelete={onDelete}
        isValidConnection={isValidConnection}
        deleteKeyCode={['Backspace', 'Delete']}
        minZoom={0.2}
        maxZoom={2}
        snapToGrid
        snapGrid={[8, 8]}
        defaultEdgeOptions={{ type: 'smoothstep' }}
        proOptions={{ hideAttribution: true }}
      >
        <Background variant={BackgroundVariant.Dots} gap={24} size={1.2} />
        <Panel position="top-left">
          <ExampleCard />
        </Panel>
        <Controls showInteractive={false} position="bottom-left" />
        <MiniMap
          style={{ width: 150, height: 110 }}
          pannable
          zoomable
          position="bottom-right"
          nodeColor={(n) => CATEGORY_COLORS[useStore.getState().specs[(n as BrickNodeT).data.brick]?.category ?? 'Data']}
          maskColor="rgba(10,12,16,0.7)"
        />
      </ReactFlow>
    </div>
  )
}

export default function Editor() {
  return (
    <div className="editor">
      <Palette />
      <Canvas />
      <Inspector />
    </div>
  )
}
