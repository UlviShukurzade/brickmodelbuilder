"""Live preview: run one real example through the model and summarize what every brick
produced, so the editor can show data changing shape and meaning as it flows.

Before training the weights are random (but stable: each brick's weights depend only on a
seed and the brick's id), so the pictures show what the *structure* does to the data.
Everything runs on the CPU and only needs one example, so it is fast enough to redo on
every edit.
"""

from __future__ import annotations

import base64
import json
import math
import threading
from collections import OrderedDict

import numpy as np
import torch
from torch import nn

from . import datasets, hub
from .graph import compile_graph
from .preprocess import decode, encode, pad_ids

MAX_MAPS = 16      # feature maps sent per brick (the first ones, so they stay comparable across examples)
MAX_SIDE = 32      # height/width cap per map
MAX_ROWS = 64      # sequence positions shown
MAX_COLS = 64      # numbers per position shown
MAX_VECTOR = 1024  # numbers shown for a flat vector
MAX_LABELS = 64    # name each number when there are at most this many
PLANE_RES = 32     # 2-D data: each brick is drawn over a PLANE_RES × PLANE_RES grid of input points
PLANE_UNITS = 16   # units drawn per brick in plane mode
PLANE_POINTS = 300 # data points drawn on the plane


class NeedsDownload(Exception):
    pass


# ---------------------------------------------------------------- examples
_cache: OrderedDict[str, datasets.Prepared] = OrderedDict()
_lock = threading.Lock()


def _prepared(cfg: dict, allow_download: bool) -> datasets.Prepared:
    did = cfg.get("id")
    b = datasets.BUILTIN.get(did or "")
    if b and b["download"] and not datasets._downloaded(did) and not allow_download:
        raise NeedsDownload(f"{b['name']} isn't on this computer yet. {b['description'].split('. ')[-1]}")
    key = json.dumps({k: v for k, v in cfg.items() if v is not None}, sort_keys=True)
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    data = datasets.load(cfg, fraction=1.0, val_split=0.2, seed=0, log=lambda *a, **k: None)
    with _lock:
        _cache[key] = data
        while len(_cache) > 3:
            _cache.popitem(last=False)
    return data


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def _signed(a: np.ndarray) -> tuple[str, float]:
    """Floats -> int8 in [-127, 127] relative to the largest magnitude (sent with it as `scale`)."""
    scale = float(np.abs(a).max()) if a.size else 0.0
    q = np.zeros(a.shape, np.int8) if scale == 0 else np.clip(np.round(a / scale * 127), -127, 127).astype(np.int8)
    return _b64(q), scale


def _r(v: float, n: int = 4) -> float:
    v = float(v)
    return round(v, n) if math.isfinite(v) else 0.0


def _feature_names(spec: dict, n: int) -> list[str] | None:
    if spec.get("kind") == "tabular":
        names = list(spec["numeric"]) + [f"{c} = {v}" for c, vals in spec["categorical"].items() for v in vals]
        return names if len(names) == n else None
    if spec.get("kind") == "vector" and n == 2:
        return ["x", "y"]
    return None


def _describe_example(data: datasets.Prepared, x_raw: torch.Tensor, y: torch.Tensor) -> dict:
    """The example as a person would look at it (pixels, a table row, text), plus its answer."""
    spec, info = data.spec, data.info
    kind = spec["kind"]
    out: dict = {"kind": kind}
    if kind == "image":
        a = x_raw.numpy().astype(np.uint8)  # [C, H, W] raw pixels
        out.update(kind="image", channels=a.shape[0], h=a.shape[1], w=a.shape[2], data=_b64(a.transpose(1, 2, 0)))
    elif kind == "text":
        out.update(text=decode(x_raw.tolist(), spec))
    elif kind == "sentences":
        out.update(kind="sentence", text=decode(x_raw.tolist(), spec, skip_special=True))
    elif kind == "tabular":
        v = x_raw.numpy()
        fields, i = [], 0
        for col, (mean, std) in spec["numeric"].items():
            fields.append({"name": col, "value": _r(v[i] * std + mean, 4)})
            i += 1
        for col, cats in spec["categorical"].items():
            block = v[i:i + len(cats)]
            fields.append({"name": col, "value": cats[int(block.argmax())] if len(cats) else ""})
            i += len(cats)
        out.update(fields=fields)
    else:  # plain numbers: a 2-D point or a sequence
        v = x_raw.numpy().astype(np.float64)
        if spec.get("mean") is not None:
            v = v * np.asarray(spec["std"]) + np.asarray(spec["mean"])
        if v.ndim == 1 and v.size == 2:
            out.update(kind="point", values=[_r(t) for t in v])
        else:
            out.update(kind="series", values=[_r(t) for t in v.reshape(-1)[:512]])

    task = info["task"]
    if task == "classification":
        names = info.get("class_names") or []
        idx = int(y)
        if idx >= 0:  # typed sentences have no known answer
            out["label"] = names[idx] if idx < len(names) else str(idx)
            out["label_index"] = idx
    elif task == "regression":
        val = y.float().numpy().reshape(-1)
        if spec.get("target_mean") is not None:
            val = val * np.asarray(spec["target_std"]) + np.asarray(spec["target_mean"])
        out["target_value"] = _r(val[0]) if val.size == 1 else [_r(t) for t in val]
    elif task == "next_token":
        out["target_text"] = decode(y.tolist(), spec)
    return out


# ---------------------------------------------------------------- tensor summaries
def _stats(a: np.ndarray) -> dict:
    return {"min": _r(a.min()), "max": _r(a.max()), "mean": _r(a.mean()), "std": _r(a.std()),
            "zeros": _r((a == 0).mean(), 3), "count": int(a.size)}


def _shrink(m: np.ndarray) -> np.ndarray:
    """[k, h, w] -> at most MAX_SIDE per side, averaging blocks of pixels (big maps are shown whole, just coarser)."""
    h, w = m.shape[1:]
    f = math.ceil(max(h, w) / MAX_SIDE)
    if f <= 1:
        return m
    hh, ww = -(-h // f) * f, -(-w // f) * f
    p = np.pad(m, ((0, 0), (0, hh - h), (0, ww - w)), mode="edge")
    return p.reshape(m.shape[0], hh // f, f, ww // f, f).mean((2, 4))


def _viz(a: np.ndarray, labels: list[str] | None = None, row_labels: list[str] | None = None) -> dict:
    """One example's tensor (no batch dimension) -> a compact picture description."""
    if a.ndim == 3:  # [maps, height, width]
        c, h, w = a.shape
        k = min(c, MAX_MAPS)
        m = _shrink(a[:k])
        data, scale = _signed(m)
        return {"kind": "maps", "count": c, "shown": k, "h": m.shape[1], "w": m.shape[2], "full_h": h, "full_w": w,
                "scale": scale, "data": data}
    if a.ndim == 2:
        t, d = a.shape
        if d == 1:  # a plain sequence of numbers
            return {"kind": "series", "values": [_r(v) for v in a[:512, 0]], "count": t}
        g = a[:MAX_ROWS, :MAX_COLS]
        data, scale = _signed(g)
        out = {"kind": "grid", "rows": g.shape[0], "cols": g.shape[1], "rows_total": t, "cols_total": d,
               "scale": scale, "data": data}
        if row_labels:
            out["row_labels"] = row_labels[: g.shape[0]]
        return out
    v = a.reshape(-1)
    shown = v[:MAX_VECTOR]
    data, scale = _signed(shown)
    out = {"kind": "vector", "count": int(v.size), "shown": int(shown.size), "scale": scale, "data": data}
    if labels and len(labels) == v.size and v.size <= MAX_LABELS:
        out["labels"] = labels
    return out


def _attention_hooks(module: nn.Module, sink: list):
    """Ask every attention layer inside `module` for its attention weights and keep them."""
    handles = []

    def pre(mod, args, kwargs):
        kwargs["need_weights"] = True
        kwargs["average_attn_weights"] = False
        return args, kwargs

    def post(mod, args, kwargs, out):
        if isinstance(out, tuple) and len(out) > 1 and out[1] is not None:
            sink.append(out[1].detach())

    for m in module.modules():
        if isinstance(m, nn.MultiheadAttention):
            handles.append(m.register_forward_pre_hook(pre, with_kwargs=True))
            handles.append(m.register_forward_hook(post, with_kwargs=True))
    return handles


def _patch_map(w: torch.Tensor) -> dict | None:
    """A vision transformer (class token + a square grid of photo patches): where the class token
    looks, as one small picture per head (uint8, each head scaled to its own strongest patch)."""
    h, t, _ = w.shape
    g = math.isqrt(t - 1)
    if t < 5 or g * g != t - 1:
        return None
    row = w[:, 0, 1:].float().clamp(min=0).cpu()
    row = row / (row.amax(1, keepdim=True) + 1e-12)
    return {"grid": g, "heads": h, "data": _b64(np.round(row.numpy() * 255).astype(np.uint8))}


def _attention_viz(w: torch.Tensor) -> dict:
    """[heads, T, T] attention weights (each row sums to 1) -> uint8 picture."""
    h, t, _ = w.shape
    n = min(t, MAX_ROWS)
    a = w[:, :n, :n].float().clamp(0, 1).cpu().numpy()
    return {"heads": h, "size": n, "size_total": t, "data": _b64(np.round(a * 255).astype(np.uint8))}


def _prediction(out: torch.Tensor, data: datasets.Prepared, y: torch.Tensor, real: int | None = None,
                own: tuple[list[str], str] | None = None, read: list[str] | None = None) -> dict | None:
    info, spec = data.info, data.spec
    task = info["task"]
    o = out.detach().float().cpu()
    if task == "classification":
        names = info.get("class_names") or []
        if own and o.ndim == 1 and o.numel() == len(own[0]) and o.numel() != len(names):
            # a downloaded model still answering with its own labels (e.g. ImageNet's 1,000 kinds of things)
            p = torch.softmax(o, -1)
            top = p.topk(min(5, p.numel()))
            idx = int(y)
            return {"kind": "own", "model": own[1], "count": len(own[0]),
                    "top": [{"label": own[0][int(i)], "p": _r(v)} for v, i in zip(top.values, top.indices)],
                    "answer": names[idx] if 0 <= idx < len(names) else None, "classes": len(names)}
        if o.ndim != 1 or o.numel() != len(names):
            return {"kind": "mismatch", "expected": len(names), "got": list(o.shape)}
        p = torch.softmax(o, -1)
        return {"kind": "probs", "labels": names, "probs": [_r(v) for v in p.tolist()], "target": int(y),
                "chance": _r(1 / max(1, len(names)))}
    if task == "regression":
        v = o.numpy().reshape(-1).astype(np.float64)
        t = y.float().numpy().reshape(-1).astype(np.float64)
        if spec.get("target_mean") is not None:
            mean, std = np.asarray(spec["target_mean"]), np.asarray(spec["target_std"])
            if v.size == mean.size:
                v = v * std + mean
            t = t * std + mean
        return {"kind": "value", "predicted": [_r(x) for x in v[:16]], "actual": [_r(x) for x in t[:16]]}
    if task == "next_token":
        vocab = spec["vocab"]
        if o.ndim != 2 or o.shape[-1] != len(vocab):
            return {"kind": "mismatch", "expected": len(vocab), "got": list(o.shape)}
        # one guess per position: "what comes after this character?" Typed text is padded on the
        # right, so only its real characters count, and the last one has no known answer yet.
        n = real or o.shape[0]
        p = torch.softmax(o[:n], -1)
        guess = p.argmax(-1)
        known = n - 1 if real else n
        y = y[:known]
        top = p[-1].topk(min(5, len(vocab)))
        res = {"kind": "next", "guesses": decode(guess.tolist(), spec),
               "top": [{"char": vocab[int(i)], "p": _r(v)} for v, i in zip(top.values, top.indices)],
               "target": decode(y.tolist(), spec), "chance": _r(1 / len(vocab)),
               "accuracy": _r((guess[:known] == y).float().mean()) if known else None}
        if spec.get("tokenizer"):  # word pieces: line them up piece by piece, not character by character
            res["guess_tokens"] = [vocab[i] for i in guess.tolist()]
            res["target_tokens"] = [vocab[i] for i in y.tolist()]
            res["read_tokens"] = (read or [])[:n]
        return res
    return None


# ---------------------------------------------------------------- activation curves
CURVE_BRICKS = ("ReLU", "ReLU6", "LeakyReLU", "GELU", "SiLU", "Tanh", "Sigmoid", "Formula")
CURVE_POINTS = 161
CURVE_DOTS = 240


def _curve(mod: nn.Module, inp: torch.Tensor) -> dict | None:
    """An activation as a curve: what it does to any number, its slope (on the way back the push
    is multiplied by it), and where this example's numbers fall on it."""
    vals = inp[0].detach().float().flatten().cpu()
    vals = vals[torch.isfinite(vals)]
    lo, hi = -4.0, 4.0
    if vals.numel():
        q = torch.quantile(vals[:: max(1, vals.numel() // 20000)], torch.tensor([0.01, 0.99]))
        # whole numbers at the ends, so the axis reads -9 to 4 rather than -8.9701 to 4
        lo, hi = float(math.floor(max(-12.0, min(lo, float(q[0]))))), float(math.ceil(min(12.0, max(hi, float(q[1])))))
    dev = next((p.device for p in mod.parameters()), inp.device)
    xs = torch.linspace(lo, hi, CURVE_POINTS, device=dev).requires_grad_(True)
    with torch.enable_grad():
        y = mod(xs)
        (g,) = torch.autograd.grad(y.sum(), xs)
    dots = vals[:: max(1, vals.numel() // CURVE_DOTS)][:CURVE_DOTS].clamp(lo, hi)
    out = {"x0": _r(lo), "x1": _r(hi), "y": [_r(v) for v in y.detach().float().cpu().tolist()],
           "slope": [_r(v) for v in g.detach().float().cpu().tolist()], "inputs": [_r(v, 3) for v in dots.tolist()]}
    learned = {k: _r(float(getattr(mod, k).detach()), 4) for k in ("a", "b") if isinstance(getattr(mod, k, None), nn.Parameter)}
    if learned:
        out["learned"] = learned
    return out


# ---------------------------------------------------------------- what a brick has learned (its weights)
MAX_FILTERS = 32


def _filter_pictures(w: np.ndarray) -> dict:
    """[n, C, h, w] weights -> little pictures, each scaled on its own. One channel: signed
    (blue/orange); three channels: as a color image (gray = 0)."""
    n, c, h, ww = w.shape
    k = min(n, MAX_FILTERS)
    w = w[:k]
    if c == 3:
        peak = np.abs(w).reshape(k, -1).max(1)[:, None, None, None] + 1e-12
        rgb = np.clip(np.round((w / peak * 0.5 + 0.5) * 255), 0, 255).astype(np.uint8)  # [k, 3, h, w]
        return {"kind": "filters", "count": n, "shown": k, "h": h, "w": ww, "channels": 3,
                "data": _b64(rgb.transpose(0, 2, 3, 1))}
    m = w.mean(1) if c > 1 else w[:, 0]
    peak = np.abs(m).reshape(k, -1).max(1)[:, None, None] + 1e-12
    q = np.clip(np.round(m / peak * 127), -127, 127).astype(np.int8)
    return {"kind": "filters", "count": n, "shown": k, "h": h, "w": ww, "channels": 1, "data": _b64(q)}


def _embedding_map(w: np.ndarray, spec: dict) -> dict | None:
    """Embedding table [vocab, dim] -> each token as a point in 2-D (the two directions in which
    the vectors differ most), so tokens the model treats alike land close together. A big
    vocabulary (word pieces) shows only the tokens the data uses most."""
    vocab = spec.get("vocab") or []
    if len(vocab) != w.shape[0] or w.shape[1] < 2:
        return None
    if len(vocab) > 512:
        common = [i for i in spec.get("common") or [] if i < len(vocab)]
        if not common:
            return None
        w, vocab = w[common], [vocab[i] for i in common]
    x = w - w.mean(0)
    _, sv, vt = np.linalg.svd(x, full_matrices=False)
    pts = x @ vt[:2].T
    pts *= np.sign(np.sum(pts ** 3, 0) + 1e-12)  # fix each axis' direction so the map doesn't flip while learning
    pts /= np.abs(pts).max() + 1e-12
    share = float((sv[:2] ** 2).sum() / ((sv ** 2).sum() + 1e-12))
    return {"kind": "embedding", "tokens": list(vocab), "points": [[_r(a, 3), _r(b, 3)] for a, b in pts.tolist()],
            "share": _r(share, 3)}


def _learned(s, by_name: dict, data: datasets.Prepared) -> dict | None:
    """Pictures of a brick's own weights, where they mean something on their own."""
    info, spec = data.info, data.spec
    image = spec.get("kind") == "image" and len(info["input_shape"]) == 3
    src = s.inputs[0] if s.inputs else None
    up = by_name.get(src)
    reads_pixels = src == "x" or (up is not None and up.type in ("Flatten", "Reshape") and up.inputs == ["x"])
    mod = s.module
    if s.type == "Conv2d" and isinstance(mod, nn.Conv2d):
        if image and src == "x":
            return _filter_pictures(mod.weight.detach().float().cpu().numpy())
        return {"kind": "deep_filters", "count": int(mod.out_channels)}
    if s.type == "Linear" and isinstance(mod, nn.Linear) and image and reads_pixels:
        c, h, w = info["input_shape"]
        if mod.in_features == c * h * w:  # each unit has one weight per pixel: draw them as a picture
            wt = mod.weight.detach().float().cpu().numpy().reshape(mod.out_features, c, h, w)
            return _filter_pictures(wt)
    if s.type == "Embedding" and isinstance(mod, nn.Embedding) and spec.get("kind") in ("text", "sentences"):
        return _embedding_map(mod.weight.detach().float().cpu().numpy(), spec)
    return None


# ---------------------------------------------------------------- why this guess
IG_STEPS = 16  # points between the plain input and the real one (integrated gradients)


def _run_from(steps: list, env: dict[str, torch.Tensor], out_name: str) -> torch.Tensor | None:
    for s in steps:
        if s.name in env or s.module is None or any(i not in env for i in s.inputs):
            continue
        env[s.name] = s.module(*[env[i] for i in s.inputs])
    return env.get(out_name)


def _why(steps: list, out_name: str | None, x: torch.Tensor, data: datasets.Prepared, real: int | None,
         own: tuple[list[str], str] | None = None, raw_hw: tuple[int, int] | None = None) -> dict | None:
    """Integrated gradients: walk from a plain input (all zeros after preprocessing: the average
    image, the average table row) to the real one and add up how much each part of the input
    pushed the model toward its answer. Positive = pushed toward the guess, negative = against."""
    if not out_name:
        return None
    info, spec = data.info, data.spec
    task, kind = info["task"], spec.get("kind")
    for s in steps:
        s.module.eval() if s.module is not None else None

    # text: token ids can't be nudged, so start from what the first brick makes of them (the embedding)
    if x.dtype == torch.long:
        first = next((s for s in steps if s.module is not None and s.inputs == ["x"]), None)
        if first is None:
            return None
        with torch.no_grad():
            start = first.module(x).detach()
        start_name, base_env = first.name, {"x": x.expand(IG_STEPS, *x.shape[1:])}
    else:
        start, start_name, base_env = x.detach().float(), "x", {}

    alphas = (torch.arange(IG_STEPS, dtype=torch.float32, device=start.device) + 0.5) / IG_STEPS
    path = (alphas.view(-1, *[1] * (start.ndim - 1)) * start).requires_grad_(True)  # baseline = zeros
    with torch.enable_grad():
        out = _run_from(steps, {**base_env, start_name: path}, out_name)
        if out is None:
            return None
        out = out.float()
        if task == "classification":
            if out.ndim != 2:
                return None
            lp = torch.log_softmax(out, -1)
            guess = int(lp[-1].argmax())
            score = lp[:, guess]
            names = info.get("class_names") or []
            if own and out.shape[-1] == len(own[0]) != len(names):  # still the downloaded model's own answers
                names = own[0]
            target = names[guess] if guess < len(names) else str(guess)
        elif task == "next_token":
            if out.ndim != 3:
                return None
            pos = (real or out.shape[1]) - 1
            lp = torch.log_softmax(out[:, pos], -1)
            guess = int(lp[-1].argmax())
            score = lp[:, guess]
            target = spec["vocab"][guess]
        else:
            score = out.reshape(out.shape[0], -1)[:, 0]
            target = None
        (grad,) = torch.autograd.grad(score.sum(), path)
    attr = (grad.mean(0) * start[0]).detach().float().cpu().numpy()  # [*input shape]

    res: dict = {"target": target, "task": task}
    if x.dtype == torch.long:  # [T, dim] -> one number per token (a character, or a word piece)
        v = attr.sum(-1)
        if real:
            v = v[:real]
        out = {**res, "kind": "tokens", "values": [_r(t) for t in v / (np.abs(v).max() + 1e-12)]}
        if spec.get("tokenizer") or kind == "sentences":
            out["tokens"] = [spec["vocab"][i] for i in x[0, : len(v)].tolist()]
        return out
    if kind == "image" and attr.ndim == 3:
        m = attr.sum(0)
        if raw_hw and tuple(m.shape) != tuple(raw_hw):  # scaled-up picture: add the pushes back up per original pixel
            m = _pool_to(m, raw_hw)
        q, scale = _signed(m)
        return {**res, "kind": "pixels", "h": m.shape[0], "w": m.shape[1], "scale": scale, "data": q}
    if kind == "tabular":
        names, vals, i = [], [], 0
        v = attr.reshape(-1)
        for col in spec["numeric"]:
            names.append(col)
            vals.append(v[i])
            i += 1
        for col, cats in spec["categorical"].items():
            names.append(col)
            vals.append(v[i:i + len(cats)].sum())
            i += len(cats)
        vals = np.asarray(vals)
        return {**res, "kind": "fields", "names": names, "values": [_r(t) for t in vals / (np.abs(vals).max() + 1e-12)]}
    v = attr.reshape(-1)
    if v.size == 2:
        return {**res, "kind": "fields", "names": ["x", "y"], "values": [_r(t) for t in v / (np.abs(v).max() + 1e-12)]}
    return {**res, "kind": "series", "values": [_r(t) for t in v[:512] / (np.abs(v).max() + 1e-12)]}


def _pool_to(m: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(m))[None, None].float()
    return torch.nn.functional.adaptive_avg_pool2d(t, hw)[0, 0].numpy()


# ---------------------------------------------------------------- 2-D data: the whole plane at once
def is_plane(data: datasets.Prepared) -> bool:
    """Points in a plane (x, y): every brick can be drawn over the whole plane, not just one example."""
    info = data.info
    return list(info["input_shape"]) == [2] and info["input_dtype"] == "float" and data.spec.get("kind") == "vector"


def _plane_extent(data: datasets.Prepared) -> tuple[np.ndarray, np.ndarray]:
    x = np.concatenate([data.x_train.numpy(), data.x_val.numpy()])
    return x.min(0) - 0.3, x.max(0) + 0.3


def _plane(data: datasets.Prepared, steps: list, out_name: str | None, device: torch.device) -> tuple[dict, dict]:
    """Run a grid of points covering the data through every brick.

    Returns (per-brick unit maps keyed by node id, plane summary with the data points and, for
    classifiers, the model's guess at every spot)."""
    lo, hi = _plane_extent(data)
    g = PLANE_RES
    xs = np.linspace(lo[0], hi[0], g)
    ys = np.linspace(hi[1], lo[1], g)  # first row = top of the picture = largest y
    gx, gy = np.meshgrid(xs, ys)
    grid = torch.tensor(np.stack([gx.ravel(), gy.ravel()], 1), dtype=torch.float32, device=device)
    env: dict[str, torch.Tensor] = {"x": data.prep(grid)}
    maps: dict[str, dict] = {}
    with torch.no_grad():
        for s in steps:
            if s.module is None or any(i not in env for i in s.inputs):
                continue
            s.module.eval()
            try:
                out = s.module(*[env[i] for i in s.inputs])
            except Exception:
                continue
            env[s.name] = out
            if out.ndim != 2:  # only bricks that give each point a plain list of numbers
                continue
            a = out.float().cpu().numpy()
            k = min(a.shape[1], PLANE_UNITS)
            m = a[:, :k].T.reshape(k, g, g)
            # each unit scaled on its own, so its shape shows even when its numbers are small
            peak = np.abs(m).reshape(k, -1).max(1)
            q = np.zeros(m.shape, np.int8)
            alive = peak > 1e-6
            q[alive] = np.clip(np.round(m[alive] / peak[alive, None, None] * 127), -127, 127).astype(np.int8)
            maps[s.node_id] = {"kind": "maps", "count": int(a.shape[1]), "shown": k, "h": g, "w": g, "full_h": g, "full_w": g,
                               "scale": float(peak.max()) if k else 0.0, "scales": [_r(v) for v in peak],
                               "dead": int((~alive).sum()), "data": _b64(q)}

    n = min(PLANE_POINTS, len(data.x_val))
    pts, lab = data.x_val[:n].numpy(), data.y_val[:n].numpy()
    plane: dict = {"res": g, "extent": [_r(lo[0]), _r(hi[0]), _r(lo[1]), _r(hi[1])],
                   "points": [[_r(a, 3), _r(b, 3), int(c)] for (a, b), c in zip(pts.tolist(), lab.tolist())],
                   "labels": data.info.get("class_names") or [], "decision": None}
    final = env.get(out_name) if out_name else None
    if final is not None and data.info["task"] == "classification" and final.ndim == 2 \
            and final.shape[1] == len(plane["labels"]):
        p = torch.softmax(final.float(), -1).cpu()
        conf, cls = p.max(-1)
        plane["decision"] = {"cls": _b64(cls.numpy().astype(np.uint8)),
                             "conf": _b64(np.round(conf.numpy() * 255).astype(np.uint8))}
    return maps, plane


# ---------------------------------------------------------------- main entry
def example(data: datasets.Prepared, index: int, text: str | None):
    """The example to look at: a held-out one, or text the builder typed. Returns (x_raw, y, real,
    index, tokens): `real` is how many tokens are real when the rest is padding, `tokens` the
    tokens as text (for text models)."""
    spec = data.spec
    index = int(index) % max(1, len(data.x_val))
    x_raw, y = data.x_val[index], data.y_val[index]
    real = None
    kind = spec["kind"]
    if text is not None and kind == "text":  # the builder typed their own text
        ctx = int(spec["context"])
        ids = encode(text, spec)[-ctx:] or [0]
        pad = 0 if spec.get("tokenizer") else spec["vocab"].index(" ") if " " in spec["vocab"] else 0
        x_raw = torch.tensor(ids + [pad] * (ctx - len(ids)), dtype=torch.long)
        y = torch.tensor(ids[1:] + [pad] * (ctx - len(ids) + 1), dtype=torch.long)
        real = len(ids)
    elif text is not None and kind == "sentences":  # a sentence of their own: no known answer
        ids = pad_ids(encode(text, spec), spec)
        x_raw, y = torch.tensor(ids, dtype=torch.long), torch.tensor(-1)
        real = max(1, sum(1 for i in ids if i != spec["pad"]))
    elif kind == "sentences":  # padding sits at the end and isn't worth looking at
        real = max(1, int((x_raw != spec["pad"]).sum()))
    tokens = [spec["vocab"][i] for i in x_raw.tolist()] if kind in ("text", "sentences") else None
    if tokens and real:
        tokens = tokens[:real]  # typed text: the padding after it is not worth looking at
    return x_raw, y, real, index, tokens


def run(graph: dict, dataset: dict, index: int = 0, seed: int = 0, text: str | None = None,
        allow_download: bool = False, compiled: tuple[bool, list] | None = None, why: bool = True) -> dict:
    """`compiled` = (ok, steps) of a model that already exists (e.g. one that is learning);
    without it the model is built fresh with random weights from `seed`."""
    if not dataset or not dataset.get("id"):
        raise ValueError("Pick a dataset first.")
    data = _prepared(dataset, allow_download)
    info, spec = data.info, data.spec
    count = len(data.x_val)
    x_raw, y, real, index, tokens = example(data, index, text)
    kind = spec["kind"]
    seq_len = int(spec["context"]) if kind in ("text", "sentences") else None

    if compiled is None:
        with torch.random.fork_rng(devices=[]):
            _, an, steps = compile_graph(graph, tuple(info["input_shape"]), info["input_dtype"], device="cpu", seed=seed)
        ok = an.ok
    else:
        ok, steps = compiled[0], compiled[1]
    device = next((p.device for s in steps if s.module is not None for p in s.module.parameters()), torch.device("cpu"))
    x = data.prep(x_raw.unsqueeze(0).to(device))

    in_node = next((n for n in graph.get("nodes", []) if n["type"] == "Input"), None)
    out_node = next((n for n in graph.get("nodes", []) if n["type"] == "Output"), None)
    nodes: dict[str, dict] = {}
    if in_node:
        a = x[0].float().cpu().numpy()
        nodes[in_node["id"]] = {"shape": list(a.shape), "stats": _stats(a),
                                "viz": {"kind": "tokens", "tokens": tokens, "ids": x_raw.tolist()[:len(tokens)]} if tokens
                                else _viz(a, _feature_names(spec, a.size))}

    env: dict[str, torch.Tensor] = {"x": x}
    by_name: dict[str, str] = {}
    # grad stays on so torch's fused fast path for transformer layers is skipped and the
    # attention hooks see every call; the cost is negligible for one example
    with torch.enable_grad():
        for s in steps:
            if s.module is None or any(i not in env for i in s.inputs):
                continue
            s.module.eval()
            sink: list[torch.Tensor] = []
            hooks = _attention_hooks(s.module, sink)
            try:
                out = s.module(*[env[i] for i in s.inputs])
            except Exception as e:  # shouldn't happen after a successful compile; report it on the brick
                nodes[s.node_id] = {"error": str(e).splitlines()[0][:200]}
                continue
            finally:
                for h in hooks:
                    h.remove()
            env[s.name] = out.detach()
            by_name[s.name] = s.node_id
            a = out[0].detach().float().cpu().numpy()
            shape = list(a.shape)
            if real and a.ndim == 2 and a.shape[0] == seq_len:
                a = a[:real]
            entry = {"shape": shape, "stats": _stats(a),
                     "viz": _viz(a, row_labels=tokens if tokens and a.ndim == 2 and a.shape[0] == len(tokens) else None)}
            if s.type in CURVE_BRICKS and len(s.inputs) == 1:
                try:
                    entry["curve"] = _curve(s.module, env[s.inputs[0]])
                except Exception:  # a picture is a bonus; never break the preview over it
                    pass
            if sink:
                w = sink[-1][0]
                entry["attention"] = _attention_viz(w[:, :real, :real] if real else w)
                if kind == "image":
                    pm = _patch_map(w)
                    if pm:
                        entry["attention_map"] = pm
            nodes[s.node_id] = entry

    out_name = None
    if out_node:
        src = next((e["source"] for e in graph.get("edges", []) if e.get("target") == out_node["id"]), None)
        feed = nodes.get(src or "")
        if src and feed and "error" not in feed:
            out_name = next((k for k, v in by_name.items() if v == src), None)
            final = env.get(out_name) if out_name else (x if src == (in_node or {}).get("id") else None)
            if final is not None:
                own = hub.own_labels(graph, int(final.shape[-1])) if final.ndim == 2 else None
                nodes[out_node["id"]] = {"shape": feed["shape"], "stats": feed["stats"],
                                         "prediction": _prediction(final[0], data, y, real, own, tokens)}
                if ok and out_name and why:
                    try:
                        raw_hw = tuple(x_raw.shape[-2:]) if kind == "image" else None
                        nodes[out_node["id"]]["why"] = _why(steps, out_name, x, data, real, own, raw_hw)
                    except Exception:  # an explanation is a bonus; never break the preview over it
                        pass

    step_by_name = {st.name: st for st in steps}
    for st in steps:
        entry = nodes.get(st.node_id)
        if st.module is not None and entry is not None and "error" not in entry:
            learned = _learned(st, step_by_name, data)
            if learned:
                entry["learned"] = learned

    plane = None
    if is_plane(data):
        maps, plane = _plane(data, steps, out_name, device)
        for nid, m in maps.items():
            if nid in nodes and "error" not in nodes[nid]:
                nodes[nid]["plane"] = m

    return {"dataset": info["name"], "task": info["task"], "index": index, "count": count, "seed": seed,
            "example": _describe_example(data, x_raw[:real] if real else x_raw,
                                         y[:max(0, real - 1)] if real and kind == "text" else y),
            "nodes": nodes, "ok": ok, "typed": text is not None and kind in ("text", "sentences"), "why_paused": not why,
            "prompt": spec.get("prompt"), "plane": plane, "pretrained": _pretrained_summary(graph, steps),
            "tokens": "word pieces" if spec.get("tokenizer") else "characters" if kind in ("text", "sentences") else None}


def _pretrained_summary(graph: dict, steps: list) -> dict | None:
    """Which downloaded model the bricks' numbers come from, and how many bricks still carry them."""
    if not any(n.get("pretrained") for n in graph.get("nodes", [])):
        return None
    rep = hub.apply(steps, graph, load=False)
    if not rep:
        return None
    names = sorted({r["from"] for r in rep.values()})
    kept = sum(1 for r in rep.values() if r["state"] == "kept")
    return {"models": names, "kept": kept, "fresh": len(rep) - kept,
            "bricks": sum(1 for n in graph.get("nodes", []) if n.get("type") not in ("Input", "Output"))}
