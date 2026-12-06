// Typed client for the Brick backend.

export type ParamSpec = {
  name: string
  kind: 'int' | 'float' | 'bool' | 'choice' | 'shape' | 'text'
  default: unknown
  label: string
  help: string
  choices: string[] | null
  min: number | null
  max: number | null
}

export type BrickSpec = {
  type: string
  label: string
  category: string
  description: string
  params: ParamSpec[]
  min_inputs: number
  max_inputs: number
}

export type Catalog = { categories: string[]; bricks: BrickSpec[] }

/** `pretrained`: the downloaded model this brick's starting numbers come from (it keeps them while its size fits). */
export type GraphNode = { id: string; type: string; params: Record<string, unknown>; position: { x: number; y: number }; pretrained?: string }
export type GraphEdge = { id?: string; source: string; target: string }
export type Graph = { nodes: GraphNode[]; edges: GraphEdge[] }

export type Task = 'classification' | 'regression' | 'next_token'

export type PretrainedState = { from: string; state: 'kept' | 'resized' | 'gone' }
export type NodeReport = { shape: number[] | null; params: number; error: string | null; warning: string | null; pretrained?: PretrainedState | null }

export type DatasetInfo = {
  id: string
  name: string
  kind: 'vector' | 'image' | 'tabular' | 'tokens' | 'text' | 'sentences'
  task: Task
  input_shape: number[]
  input_dtype: 'float' | 'long'
  output_shape: number[]
  class_names: string[] | null
  target?: string
  features?: string[]
  dropped?: string[]
  vocab_size?: number // text: number of different characters (or word pieces)
  context?: number // text: characters (or word pieces) the model reads at once
  characters?: number
  tokenizer?: string | null // the downloaded model whose word pieces the text is split into
}

export type Analysis = {
  ok: boolean
  issues: string[]
  total_params: number
  input_shape: number[] | null
  output_shape: number[] | null
  nodes: Record<string, NodeReport>
  dataset?: DatasetInfo
  fine_tune?: { model: string; labels: number; classes: number } // a downloaded model still giving its own answers
}

/** `prepare` and `tokenizer`: what a downloaded model needs (its picture size and colors, its word pieces). */
export type DatasetConfig = {
  id: string
  target?: string
  task?: string
  exclude?: string[]
  image_size?: number
  context?: number
  prepare?: { size: number; mean: number[]; std: number[] }
  tokenizer?: string
}

export type ColumnInfo = { name: string; numeric: boolean; unique: number; missing: number; sample: string[] }

export type DatasetEntry = {
  id: string
  name: string
  kind: string
  task?: string
  description: string
  size: string
  download: boolean
  downloaded: boolean
  uploaded?: boolean
  preview?: string
  class_names?: string[]
  input_shape?: number[]
  output_shape?: number[]
  columns?: ColumnInfo[]
  classes?: string[]
}

export type TrainConfig = {
  epochs: number
  batch_size: number
  lr: number
  optimizer: string
  weight_decay: number
  scheduler: string
  device: string
  data_fraction: number
  val_split: number
  augment: boolean
  clip_grad: number
  seed: number
}

export type Project = {
  id: string
  name: string
  template?: string
  graph: Graph
  dataset: DatasetConfig | null
  training: TrainConfig
  created: number
  updated: number
}

export type ProjectSummary = Pick<Project, 'id' | 'name' | 'updated' | 'created' | 'dataset'>

/** A model on Hugging Face that Brick can open as bricks. */
export type HubModel = {
  repo: string
  key: string
  name: string
  family: string
  subtitle: string
  description: string
  size: string
  state: 'none' | 'checking' | 'downloading' | 'converting' | 'ready' | 'error'
  group?: 'small' | 'big' | 'other' // small: quick on most laptops; big: needs more memory and patience
  done?: number
  total?: number
  error?: string
}

export type Template = {
  id: string
  name: string
  subtitle: string
  description: string
  graph: Graph
  dataset: DatasetConfig | null
}

export type EpochMetric = {
  epoch: number
  train_loss: number
  val_loss: number
  train_acc?: number
  val_acc?: number
  val_mae?: number
  val_ppl?: number
  time: number
  lr: number
}

export type StepMetric = { step: number; epoch: number; loss: number }
export type LogLine = { t: number; msg: string; level: string }

export type Insights = {
  boundary?: { res: number; extent: [number, number, number, number]; cls: number[]; conf: number[]; points: [number, number, number][] }
  confusion?: { labels: string[]; matrix: number[][] }
  gallery?: { img: string; pred: string; true: string; conf: number }[]
  pred_vs_actual?: { pred: number[]; actual: number[] }
  samples?: TextSample[]
}

export type TextSample = { epoch: number; prompt: string; text: string; best?: boolean }

export type RunStatus = 'queued' | 'preparing' | 'running' | 'completed' | 'stopped' | 'failed'

export type RunSummary = {
  id: string
  project_id: string
  project_name: string
  status: RunStatus
  created: number
  finished: number | null
  epoch: number
  epochs: number
  progress: number
  best: Partial<EpochMetric> | null
  dataset: DatasetConfig
  dataset_name?: string
  task?: Task
  device: string
  params: number
  error: string | null
  config: TrainConfig
}

export type RunState = RunSummary & {
  metrics: EpochMetric[]
  steps: StepMetric[]
  steps_total: number
  logs: LogLine[]
  logs_total: number
  insights: Insights
  throughput: number
  info: Partial<DatasetInfo>
}

export type PublicSpec = {
  kind: 'vector' | 'image' | 'tabular' | 'tokens' | 'text' | 'sentences'
  task: Task
  prompt?: string
  context?: number
  class_names?: string[] | null
  input_shape?: number[]
  channels?: number
  size?: number[]
  background?: string
  shape?: number[]
  target?: string
  numeric?: Record<string, [number, number]>
  categorical?: Record<string, string[]>
  tokenizer?: string | null
}

export type Deployment = {
  name: string
  run_id: string
  created: number
  calls: number
  last_call?: number
  project_name?: string
  dataset_name?: string
  best?: Partial<EpochMetric> | null
  spec: PublicSpec
  example: unknown
  url: string
}

export type Prediction = {
  label?: string
  class_index?: number
  confidence?: number
  top?: { label: string; probability: number }[]
  value?: number | number[]
  prompt?: string // text models
  completion?: string
  text?: string
}

export type PredictResponse = { predictions: Prediction[]; prediction?: Prediction; latency_ms: number }

// ---------------------------------------------------------------- live preview
/** Numbers are sent as base64 int8 in [-127, 127]; multiply by scale/127 for the real value. */
export type MapsViz = {
  kind: 'maps'
  count: number
  shown: number
  h: number
  w: number
  full_h: number
  full_w: number
  scale: number
  data: string
  scales?: number[] // plane maps: each unit is scaled on its own
  dead?: number // plane maps: units that are zero everywhere
}
export type GridViz = { kind: 'grid'; rows: number; cols: number; rows_total: number; cols_total: number; scale: number; data: string; row_labels?: string[] }
export type VectorViz = { kind: 'vector'; count: number; shown: number; scale: number; data: string; labels?: string[] }
export type SeriesViz = { kind: 'series'; values: number[]; count: number }
export type TokensViz = { kind: 'tokens'; tokens: string[]; ids: number[] }
export type Viz = MapsViz | GridViz | VectorViz | SeriesViz | TokensViz

export type AttentionViz = { heads: number; size: number; size_total: number; data: string } // uint8, weight × 255
/** A vision transformer: where its class token looks, one grid × grid picture per head (uint8, each head scaled to its max). */
export type PatchMapViz = { grid: number; heads: number; data: string }

export type PreviewPrediction =
  | { kind: 'probs'; labels: string[]; probs: number[]; target: number; chance: number } // target -1: typed, no known answer
  | {
      kind: 'next'
      guesses: string
      top: { char: string; p: number }[]
      target: string
      chance: number
      accuracy: number | null
      guess_tokens?: string[] // word pieces, lined up piece by piece
      target_tokens?: string[]
      read_tokens?: string[]
    }
  | { kind: 'own'; model: string; count: number; top: { label: string; p: number }[]; answer: string | null; classes: number }
  | { kind: 'value'; predicted: number[]; actual: number[] }
  | { kind: 'mismatch'; expected: number; got: number[] }

export type TensorStats = { min: number; max: number; mean: number; std: number; zeros: number; count: number }

export type PreviewNode = {
  shape?: number[]
  stats?: TensorStats
  viz?: Viz
  attention?: AttentionViz
  attention_map?: PatchMapViz
  prediction?: PreviewPrediction | null
  why?: WhyViz | null // Output: what pushed the model toward its guess
  plane?: MapsViz // 2-D data: what each unit outputs at every spot of the plane
  learned?: LearnedViz // pictures of the brick's own weights
  curve?: CurveViz // activations: what it does to any number, and where this example's numbers fall
  error?: string
}

/** An activation as a curve from x0 to x1: its output (y) and slope at evenly spaced points, this
 * example's numbers going in, and (Custom activation) the learned numbers a and b as they are now. */
export type CurveViz = { x0: number; x1: number; y: number[]; slope: number[]; inputs: number[]; learned?: { a?: number; b?: number } }

/** What a brick has learned: its weights, drawn where they mean something on their own. */
export type FiltersViz = { kind: 'filters'; count: number; shown: number; h: number; w: number; channels: 1 | 3; data: string } // 1: int8 per filter; 3: uint8 RGB, 128 = 0
export type EmbeddingViz = { kind: 'embedding'; tokens: string[]; points: [number, number][]; share: number }
export type DeepFiltersViz = { kind: 'deep_filters'; count: number }
export type LearnedViz = FiltersViz | EmbeddingViz | DeepFiltersViz

/** Why this guess: how much each part of the input pushed toward the answer (+) or against it (−). */
type WhyBase = { target: string | null; task: Task }
export type WhyViz =
  | (WhyBase & { kind: 'pixels'; h: number; w: number; scale: number; data: string }) // int8
  | (WhyBase & { kind: 'tokens'; values: number[]; tokens?: string[] }) // one per character (or word piece), max |v| = 1
  | (WhyBase & { kind: 'fields'; names: string[]; values: number[] })
  | (WhyBase & { kind: 'series'; values: number[] })

/** 2-D data: the whole input plane, the data on it and the model's guess at every spot. */
export type PlaneInfo = {
  res: number
  extent: [number, number, number, number] // x min, x max, y min, y max
  points: [number, number, number][] // x, y, class
  labels: string[]
  decision: { cls: string; conf: string } | null // uint8 res × res, top row = largest y
}

export type LivePoint = { step: number; loss: number | null; acc: number | null }

/** Watch it learn: where the model is in its training right inside the editor. */
export type LiveInfo = {
  can_learn: boolean
  reason: string | null
  step: number
  trained: number
  history: LivePoint[]
  batch_size: number
  train_size: number
  device: string
  examples_seen: number
  seconds: number
  chance: number | null
  lr: number
  mistakes: Mistakes | null
}

export type MistakeThumb =
  | { kind: 'image'; channels: number; h: number; w: number; data: string }
  | { kind: 'text'; text: string }
  | { kind: 'series'; values: number[] }

/** Held-out examples the model gets wrong (classification) or misses most (numbers). */
export type Mistakes =
  | { kind: 'wrong'; count: number; total: number; items: { index: number; guess: string; sure: number; answer: string; thumb: MistakeThumb }[] }
  | { kind: 'misses'; count: number; total: number; typical: number; items: { index: number; guess: number; answer: number; off: number; thumb: MistakeThumb }[] }

export type PreviewExample = {
  kind: 'image' | 'text' | 'sentence' | 'tabular' | 'point' | 'series' | string
  channels?: number
  h?: number
  w?: number
  data?: string // image: base64 uint8, height × width × channels
  text?: string
  fields?: { name: string; value: string | number }[]
  values?: number[]
  label?: string
  label_index?: number
  target_value?: number | number[]
  target_text?: string
}

export type Preview = {
  dataset: string
  task: Task
  index: number
  count: number
  seed: number
  example: PreviewExample
  nodes: Record<string, PreviewNode>
  ok: boolean
  typed: boolean
  prompt?: string | null // text datasets: a natural way to start typing
  plane?: PlaneInfo | null
  live?: LiveInfo
  race?: RaceInfo // the pinned model A, learning alongside
  pretrained?: { models: string[]; kept: number; fresh: number; bricks: number } | null // bricks starting from a download
  tokens?: 'characters' | 'word pieces' | null
  why_paused?: boolean // big models explain their guess only while paused
}

/** Race: the pinned model ("A") learning alongside yours, on the same batches. */
export type RaceInfo = { live: LiveInfo; prediction: PreviewPrediction | null; plane: { cls: string; conf: string } | null }

export type PreviewResponse = Preview | { needs_download: true; message: string }

export type PreviewOptions = { index: number; seed: number; text: string | null }

// ---------------------------------------------------------------- one learning step, slowly
/** The Output's answer, and how it should change (classification: right answer minus probabilities). */
export type BackpropAnswer =
  | { kind: 'classes'; labels: string[]; probs: number[]; right: number; push: number[] }
  | { kind: 'next'; right_p: number; positions: number }
  | { kind: 'value'; predicted: number[]; actual: number[] }

export type InputPush =
  | { kind: 'pixels'; h: number; w: number; scale: number; data: string } // int8, + = brighter would help
  | { kind: 'values'; values: number[]; names: string[] | null; viz: Viz }

/** One brick on the way back: how its output should change ("push", orange up, blue down), how much
 * blame reached it, and how its weights change in the step. */
export type BackpropNode = {
  push?: Viz
  blame: number
  off?: number // ReLU: share of its numbers that were 0 and so pass no blame back
  weights?: { change: number; relative: number; viz?: Viz; filters?: FiltersViz; rows?: number }
  input_push?: InputPush
}

export type Backprop =
  | {
      can: true
      loss: number
      answer: BackpropAnswer
      nodes: Record<string, BackpropNode>
      order: string[] // node ids in the order the blame reaches them, from the last brick back to the Input
      output: string | null
      lr: number
      capped: boolean // the pushes were so big the step was scaled down
      index: number
      applied: boolean
      after?: BackpropAnswer
      right_before?: number | null
      right_after?: number | null
      score_before?: number | null
      score_after?: number | null
      loss_before?: number | null
      loss_after?: number | null
      preview?: Preview
    }
  | { can: false; reason: string }

export type SystemInfo = { torch: string; devices: string[]; defaults: TrainConfig; data_dir: string }

async function req<T>(method: string, url: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method, headers: {} }
  if (body instanceof FormData) init.body = body
  else if (body !== undefined) {
    init.body = JSON.stringify(body)
    ;(init.headers as Record<string, string>)['Content-Type'] = 'application/json'
  }
  const res = await fetch(url, init)
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    try {
      const j = await res.json()
      if (j.detail) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    } catch {
      /* not json */
    }
    throw new Error(msg)
  }
  const ct = res.headers.get('content-type') || ''
  return (ct.includes('application/json') ? res.json() : res.text()) as Promise<T>
}

export const api = {
  system: () => req<SystemInfo>('GET', '/api/system'),
  catalog: () => req<Catalog>('GET', '/api/catalog'),
  templates: () => req<Template[]>('GET', '/api/templates'),
  analyze: (graph: Graph, dataset: DatasetConfig | null) => req<Analysis>('POST', '/api/analyze', { graph, dataset }),
  codegen: (graph: Graph) => req<string>('POST', '/api/codegen', { graph }),
  preview: (graph: Graph, dataset: DatasetConfig, opts: PreviewOptions, download = false) =>
    req<PreviewResponse>('POST', '/api/preview', { graph, dataset, ...opts, download }),
  live: (
    session: string,
    graph: Graph,
    dataset: DatasetConfig,
    opts: PreviewOptions,
    steps: number,
    config: Partial<TrainConfig> | undefined,
    download = false,
    race: Graph | null = null,
  ) => req<PreviewResponse>('POST', '/api/live', { session, graph, dataset, ...opts, steps, config, download, race }),
  backprop: (session: string, graph: Graph, dataset: DatasetConfig, opts: PreviewOptions, config: Partial<TrainConfig> | undefined, lr: number, apply: boolean) =>
    req<Backprop>('POST', '/api/backprop', { session, graph, dataset, ...opts, config, lr, apply }),

  models: () => req<HubModel[]>('GET', '/api/models'),
  downloadModel: (repo: string) => req<HubModel>('POST', '/api/models', { repo }),
  modelStatus: (repo: string) => req<HubModel>('GET', `/api/models/status?repo=${encodeURIComponent(repo)}`),
  createFromModel: (model: string) => req<Project>('POST', '/api/projects/from-model', { model }),

  projects: () => req<ProjectSummary[]>('GET', '/api/projects'),
  project: (id: string) => req<Project>('GET', `/api/projects/${id}`),
  createProject: (template: string, name?: string) => req<Project>('POST', '/api/projects', { template, name }),
  saveProject: (p: Partial<Project> & { id: string }) => req<Project>('PUT', `/api/projects/${p.id}`, p),
  deleteProject: (id: string) => req('DELETE', `/api/projects/${id}`),

  datasets: () => req<DatasetEntry[]>('GET', '/api/datasets'),
  describe: (cfg: DatasetConfig) => req<DatasetInfo>('POST', '/api/datasets/describe', cfg),
  upload: (file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return req<DatasetEntry & { default_target?: string; default_task?: string; header?: string[]; preview?: string[][] }>(
      'POST',
      '/api/datasets/upload',
      fd,
    )
  },
  deleteDataset: (id: string) => req('DELETE', `/api/datasets/${id}`),

  startRun: (project_id: string, graph: Graph, dataset: DatasetConfig, config: TrainConfig) =>
    req<RunSummary>('POST', '/api/runs', { project_id, graph, dataset, config }),
  runs: (projectId?: string) => req<RunSummary[]>('GET', `/api/runs${projectId ? `?project_id=${projectId}` : ''}`),
  run: (id: string, sinceStep = 0, sinceLog = 0) =>
    req<RunState>('GET', `/api/runs/${id}?since_step=${sinceStep}&since_log=${sinceLog}`),
  stopRun: (id: string) => req('POST', `/api/runs/${id}/stop`),
  deleteRun: (id: string) => req('DELETE', `/api/runs/${id}`),
  exportUrl: (id: string, fmt: string, name: string) => `/api/runs/${id}/export/${fmt}?name=${encodeURIComponent(name)}`,

  deployments: () => req<Deployment[]>('GET', '/api/deployments'),
  deploy: (run_id: string, name: string) => req<Deployment>('POST', '/api/deployments', { run_id, name }),
  undeploy: (name: string) => req('DELETE', `/api/deployments/${name}`),
  predict: (name: string, inputs: unknown) => req<PredictResponse>('POST', `/api/deployments/${name}/predict`, { inputs }),
}
