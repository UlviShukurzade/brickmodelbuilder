"""Compile a visual graph (nodes + edges JSON) into a real torch.nn.Module.

The same pass does shape inference: bricks are built in topological order, each one
from the actual output shapes of its upstream bricks, so the editor can show a live
shape on every brick and point at the exact brick that is wired wrong.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from .layers import REGISTRY, BrickError, Shape, fmt


@dataclass
class Step:
    name: str          # python identifier, also the attribute name -> stable state_dict keys
    node_id: str
    type: str
    params: dict
    inputs: list[str]  # names of upstream steps (or "x" for the model input)
    init_code: str | None = None
    module: nn.Module | None = field(default=None, repr=False, compare=False)


@dataclass
class NodeReport:
    shape: list[int] | None = None
    params: int = 0
    error: str | None = None
    warning: str | None = None
    pretrained: dict | None = None  # {"from": model name, "state": kept | resized | gone} for downloaded bricks


@dataclass
class Analysis:
    nodes: dict[str, NodeReport] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)  # graph-level problems
    total_params: int = 0
    input_shape: list[int] | None = None
    output_shape: list[int] | None = None

    @property
    def ok(self) -> bool:
        return not self.issues and not any(r.error for r in self.nodes.values())

    def to_json(self) -> dict:
        return {
            "ok": self.ok,
            "issues": self.issues,
            "total_params": self.total_params,
            "input_shape": self.input_shape,
            "output_shape": self.output_shape,
            "nodes": {k: vars(v) for k, v in self.nodes.items()},
        }


class GraphModule(nn.Module):
    """Executes the compiled plan. Sub-modules are plain attributes named after each
    brick (e.g. `conv2d_1`) so weights line up 1:1 with the exported PyTorch code."""

    def __init__(self, steps: list[Step], output: str):
        super().__init__()
        self.plan = [(s.name, list(s.inputs)) for s in steps]
        self.output = output

    def forward(self, x):
        env = {"x": x}
        for name, inputs in self.plan:
            env[name] = getattr(self, name)(*[env[i] for i in inputs])
        return env[self.output]


class CompileError(Exception):
    def __init__(self, analysis: Analysis):
        self.analysis = analysis
        problems = list(analysis.issues) + [f"{k}: {v.error}" for k, v in analysis.nodes.items() if v.error]
        super().__init__("; ".join(problems) or "graph is invalid")


def _ident(s: str) -> str:
    s = re.sub(r"(?<!^)(?=[A-Z][a-z])", "_", s).lower()
    s = re.sub(r"[^a-z0-9_]", "_", s)
    return s or "layer"


def _clean_error(e: Exception) -> str:
    msg = str(e).strip().split("\n")[0]
    if "mat1 and mat2 shapes cannot be multiplied" in msg:
        return "Shape mismatch in a matrix multiply: " + msg
    if "Expected tensor for argument #1 'indices'" in msg or "indices" in msg and "Long" in msg:
        return "Embedding needs integer token ids — set the Input's data type to 'long'."
    return msg[:300]


def _topo(nodes: dict[str, dict], incoming: dict[str, list[str]], outgoing: dict[str, list[str]]) -> list[str] | None:
    indeg = {n: len(incoming[n]) for n in nodes}
    # stable: top-to-bottom, then left-to-right, then id
    def key(nid: str):
        pos = nodes[nid].get("position") or {}
        return (pos.get("y", 0), pos.get("x", 0), nid)

    ready = sorted([n for n, d in indeg.items() if d == 0], key=key)
    order: list[str] = []
    while ready:
        n = ready.pop(0)
        order.append(n)
        for m in outgoing[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                ready.append(m)
        ready.sort(key=key)
    return order if len(order) == len(nodes) else None


def compile_graph(graph: dict, input_shape: Shape | None = None, input_dtype: str | None = None,
                  device: str = "meta", expected_output: Shape | None = None,
                  seed: int | None = None, pretrained: bool = True) -> tuple[GraphModule | None, Analysis, list[Step]]:
    """Build the model. `device="meta"` infers shapes without allocating any weights,
    so analyzing huge models while editing is instant. Returns (module, analysis, steps);
    module is None when the graph has errors.

    With `seed`, every brick's random starting weights depend only on the seed and the brick's
    own id, so editing one brick never reshuffles the weights of the others (used by previews).

    Bricks that come from a downloaded model start from its learned numbers instead, for as long as
    they still fit (with `pretrained`; on the meta device that is only checked)."""
    an = Analysis()
    raw_nodes = [n for n in graph.get("nodes", []) if n.get("type") in REGISTRY or n.get("type") in ("Input", "Output")]
    nodes = {n["id"]: n for n in raw_nodes}
    for n in graph.get("nodes", []):
        if n["id"] not in nodes:
            an.nodes[n["id"]] = NodeReport(error=f"Unknown brick type '{n.get('type')}'.")
    for nid in nodes:
        an.nodes[nid] = NodeReport()

    incoming: dict[str, list[str]] = {n: [] for n in nodes}
    outgoing: dict[str, list[str]] = {n: [] for n in nodes}
    for e in graph.get("edges", []):
        s, t = e.get("source"), e.get("target")
        if s in nodes and t in nodes and s != t and s not in incoming[t]:
            incoming[t].append(s)
            outgoing[s].append(t)

    def pos(nid: str):
        p = nodes[nid].get("position") or {}
        return (p.get("x", 0), p.get("y", 0))

    for t in incoming:  # merge inputs are ordered left-to-right on the canvas
        incoming[t].sort(key=pos)

    inputs = [n for n in nodes.values() if n["type"] == "Input"]
    outputs = [n for n in nodes.values() if n["type"] == "Output"]
    if len(inputs) != 1:
        an.issues.append("Add exactly one Input brick." if not inputs else "Only one Input brick is supported.")
    if len(outputs) != 1:
        an.issues.append("Add exactly one Output brick." if not outputs else "Only one Output brick is supported.")

    order = _topo(nodes, incoming, outgoing)
    if order is None:
        an.issues.append("The graph has a loop. Data must flow one way, from Input to Output.")
        return None, an, []
    if an.issues:
        return None, an, []

    in_node, out_node = inputs[0], outputs[0]
    ip = in_node.get("params") or {}
    shape = tuple(int(v) for v in (input_shape or ip.get("shape") or []))
    dtype = input_dtype or ip.get("dtype", "float")
    if not shape or any(v <= 0 for v in shape):
        an.nodes[in_node["id"]].error = "Input shape must be a list of positive numbers, e.g. 1,28,28."
        return None, an, []
    an.input_shape = list(shape)

    # only bricks on a path Input -> Output are part of the model
    def reach(start: str, edges: dict[str, list[str]]) -> set[str]:
        seen, stack = {start}, [start]
        while stack:
            for m in edges[stack.pop()]:
                if m not in seen:
                    seen.add(m)
                    stack.append(m)
        return seen

    live = reach(in_node["id"], outgoing) & reach(out_node["id"], incoming)
    if out_node["id"] not in live:
        an.issues.append("Connect the Input to the Output through your layers.")

    tdtype = torch.long if dtype == "long" else torch.float32
    dev = torch.device(device)
    names: dict[str, str] = {in_node["id"]: "x"}
    shapes: dict[str, Shape] = {in_node["id"]: shape}
    values: dict[str, torch.Tensor] = {}
    counters: dict[str, int] = {}
    steps: list[Step] = []
    modules: dict[str, nn.Module] = {}

    def dummy(shp: Shape, on: torch.device) -> torch.Tensor:
        if tdtype == torch.long:
            return torch.zeros((2, *shp), dtype=torch.long, device=on)
        return torch.zeros((2, *shp), dtype=torch.float32, device=on)

    values[in_node["id"]] = dummy(shape, dev)
    an.nodes[in_node["id"]].shape = list(shape)

    for nid in order:
        node = nodes[nid]
        rep = an.nodes[nid]
        if node["type"] == "Input":
            continue
        if nid not in live:
            if node["type"] != "Output":
                rep.warning = "Not connected between Input and Output — ignored."
            continue
        brick = REGISTRY[node["type"]]
        ups = incoming[nid]
        if any(an.nodes[u].error or u not in shapes for u in ups):
            rep.warning = "Waiting for an upstream brick to be fixed."
            continue
        n_in = len(ups)
        if n_in < brick.min_inputs or (brick.max_inputs >= 0 and n_in > brick.max_inputs):
            if brick.max_inputs == 1:
                rep.error = f"{brick.label} takes exactly one input, but {n_in} are connected."
            else:
                rep.error = f"{brick.label} needs at least {brick.min_inputs} inputs, but {n_in} connected."
            continue
        in_shapes = [shapes[u] for u in ups]

        if node["type"] == "Output":
            shapes[nid] = in_shapes[0]
            names[nid] = names[ups[0]]
            rep.shape = list(in_shapes[0])
            an.output_shape = list(in_shapes[0])
            if expected_output is not None and tuple(in_shapes[0]) != tuple(expected_output):
                rep.error = (f"The dataset needs an output of {fmt(tuple(expected_output))} but the model produces "
                             f"{fmt(tuple(in_shapes[0]))}. Adjust the last layer (e.g. a Linear with {expected_output[-1]} units).")
            continue

        params = {p.name: p.default for p in brick.params}
        params.update(node.get("params") or {})
        base = _ident(node["type"])
        counters[base] = counters.get(base, 0) + 1
        name = f"{base}_{counters[base]}"
        if seed is not None:
            torch.manual_seed(seed * 1_000_003 + zlib.crc32(nid.encode()))
        try:
            mod = None
            key = node.get("pretrained") if pretrained and dev.type != "meta" else None
            if key:  # its numbers will come from the download: skip making random ones first (big models open faster)
                from . import hub

                shell, code = _build(brick, params, in_shapes, torch.device("meta"))
                if hub.fits(key, nid, shell):
                    mod = shell.to_empty(device=dev)
            if mod is None:
                mod, code = _build(brick, params, in_shapes, dev)
            mod.eval()
            with torch.no_grad():
                out = _run(mod, [values[u] for u in ups], dev, brick, params, in_shapes)
        except BrickError as e:
            rep.error = str(e)
            continue
        except Exception as e:  # torch errors -> readable message on the brick
            rep.error = _clean_error(e)
            continue
        if isinstance(out, tuple):  # (module, tensor) when we had to fall back to CPU
            mod, out = out
        if not isinstance(out, torch.Tensor):
            rep.error = "This brick did not produce a tensor."
            continue
        out_shape = tuple(out.shape[1:])
        if len(out.shape) == 0 or out.shape[0] != 2:
            rep.error = "This brick mixes up the batch dimension."
            continue
        shapes[nid] = out_shape
        values[nid] = out if out.device == dev else out.to(dev) if device != "meta" else torch.empty(out.shape, dtype=out.dtype, device=dev)
        names[nid] = name
        rep.shape = list(out_shape)
        rep.params = sum(p.numel() for p in mod.parameters())
        modules[name] = mod
        steps.append(Step(name, nid, node["type"], params, [names[u] for u in ups], code, mod))

    an.total_params = sum(r.params for r in an.nodes.values())
    if any(n.get("pretrained") for n in nodes.values()):
        from . import hub

        for nid, rep_ in hub.apply(steps, graph, load=pretrained and dev.type != "meta").items():
            an.nodes[nid].pretrained = rep_
    if not an.ok or out_node["id"] not in names:
        return None, an, steps

    gm = GraphModule(steps, names[out_node["id"]])
    for name, mod in modules.items():
        gm.add_module(name, mod)
    gm.train()
    return gm, an, steps


def _build(brick, params, in_shapes, dev):
    if dev.type == "meta":
        with torch.device("meta"):
            return brick.make(params, in_shapes)
    return brick.make(params, in_shapes)


def _run(mod, xs, dev, brick, params, in_shapes):
    try:
        return mod(*xs)
    except (NotImplementedError, RuntimeError) as e:
        if dev.type != "meta" or ("meta" not in str(e).lower() and not isinstance(e, NotImplementedError)):
            raise
    # some kernels have no meta implementation: retry on CPU with real (small) tensors
    cpu_mod, _ = brick.make(params, in_shapes)
    cpu_mod.eval()
    cpu_xs = [torch.zeros(x.shape, dtype=x.dtype) for x in xs]
    return cpu_mod, cpu_mod(*cpu_xs)


def build_model(graph: dict, input_shape: Shape, input_dtype: str, expected_output: Shape | None = None,
                pretrained: bool = True) -> tuple[GraphModule, Analysis, list[Step]]:
    gm, an, steps = compile_graph(graph, input_shape, input_dtype, device="cpu", expected_output=expected_output,
                                  pretrained=pretrained)
    if gm is None:
        raise CompileError(an)
    return gm, an, steps


def analyze(graph: dict, input_shape: Shape | None = None, input_dtype: str | None = None,
            expected_output: Shape | None = None) -> dict[str, Any]:
    _, an, _ = compile_graph(graph, input_shape, input_dtype, device="meta", expected_output=expected_output)
    return an.to_json()
