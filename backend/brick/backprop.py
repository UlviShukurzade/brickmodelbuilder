"""One learning step, slowly: the backward pass on one example, brick by brick.

After the model guesses, the error travels back from the Output: every brick learns how its
output should have been different (its "push"), passes blame on to the brick before it, and
works out how to nudge its own weights. This module computes all of that for the example the
builder is looking at, on the same model Watch it learn trains, so a step taken here carries on
into learning.

The step is plain gradient descent on this one example: every weight moves by
-step size × (how the error changes with it). The gradient is capped first (at a total size of
CAP), so a step can't wreck a big model.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import live, preview, trainer

CAP = 5.0  # largest total gradient size used for a step


def _loss(out: torch.Tensor, y: torch.Tensor, task: str, real: int | None) -> torch.Tensor:
    if task == "classification":
        return F.cross_entropy(out, y.view(1))
    if task == "next_token":
        known = (real - 1) if real else out.shape[1]  # typed text: the last real token has no known next one
        return F.cross_entropy(out[0, :known], y[:known])
    return F.mse_loss(out, y.view(1, *y.shape).float())


def _pushed(a: np.ndarray, real: int | None, seq_len: int | None, tokens) -> dict:
    """A brick's push as a picture, drawn the same way as what it puts out."""
    if real and a.ndim == 2 and a.shape[0] == seq_len:
        a = a[:real]
    return preview._viz(a, row_labels=tokens if tokens and a.ndim == 2 and a.shape[0] == len(tokens) else None)


def _weights(st, data, scale: float, lr: float) -> dict | None:
    """How much this brick's weights change, and a picture of the change where there's a readable one."""
    params = [p for p in st.module.parameters() if p.grad is not None]
    if not params:
        return None
    change = math.sqrt(sum(float((p.grad * (lr * scale)).pow(2).sum()) for p in params))
    size = math.sqrt(sum(float(p.detach().pow(2).sum()) for p in params)) or 1.0
    out: dict = {"change": round(change, 6), "relative": round(change / size, 6)}
    mod = st.module
    w = getattr(mod, "weight", None)
    if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d)) and w is not None and w.grad is not None:
        d = (-lr * scale * w.grad).detach().float().cpu().numpy()
        out["viz"] = preview._viz(d.reshape(d.shape[0], -1))  # one row per unit (or filter), one column per input
        info, spec = data.info, data.spec
        if isinstance(mod, nn.Conv2d) and st.inputs == ["x"] and spec.get("kind") == "image" and len(info["input_shape"]) == 3:
            out["filters"] = preview._filter_pictures(d)
    elif isinstance(mod, nn.Embedding) and w is not None and w.grad is not None:
        out["rows"] = int((w.grad.abs().sum(1) > 0).sum())  # only the tokens in this example change
    return out


def _input_push(x: torch.Tensor, x_raw: torch.Tensor, data) -> dict | None:
    if x.grad is None:
        return None
    g = (-x.grad[0]).detach().float().cpu().numpy()
    spec = data.spec
    if spec.get("kind") == "image" and g.ndim == 3:
        m = g.sum(0)
        if tuple(m.shape) != tuple(x_raw.shape[-2:]):
            m = preview._pool_to(m, tuple(x_raw.shape[-2:]))
        q, scale = preview._signed(m)
        return {"kind": "pixels", "h": m.shape[0], "w": m.shape[1], "scale": scale, "data": q}
    v = g.reshape(-1)
    names = preview._feature_names(spec, v.size)
    return {"kind": "values", "values": [preview._r(t, 5) for t in v[:64]], "names": names, "viz": preview._viz(v, names)}


def _answer(out: torch.Tensor, y: torch.Tensor, data, real: int | None) -> dict:
    """The Output: what it said, and how its answer should change."""
    task, info, spec = data.info["task"], data.info, data.spec
    o = out.detach().float().cpu()
    if task == "classification":
        p = torch.softmax(o[0], -1)
        names = info.get("class_names") or [str(i) for i in range(p.numel())]
        return {"kind": "classes", "labels": names, "probs": [preview._r(v) for v in p.tolist()], "right": int(y),
                "push": [preview._r(v) for v in (torch.nn.functional.one_hot(y.view(1).cpu(), p.numel())[0] - p).tolist()]}
    if task == "next_token":
        known = (real - 1) if real else o.shape[1]
        p = torch.softmax(o[0, :known], -1)
        right = p[torch.arange(known), y[:known].cpu()]
        return {"kind": "next", "right_p": preview._r(float(right.mean())), "positions": known}
    v = o.reshape(-1).numpy().astype(np.float64)
    t = y.float().cpu().reshape(-1).numpy().astype(np.float64)
    if spec.get("target_mean") is not None:
        mean, std = np.asarray(spec["target_mean"]), np.asarray(spec["target_std"])
        if v.size == mean.size:
            v = v * std + mean
        t = t * std + mean
    return {"kind": "value", "predicted": [preview._r(a) for a in v[:8]], "actual": [preview._r(a) for a in t[:8]]}


def _right_p(ans: dict) -> float | None:
    if ans["kind"] == "classes":
        return ans["probs"][ans["right"]]
    if ans["kind"] == "next":
        return ans["right_p"]
    return None


def step(sid: str, graph: dict, dataset: dict, seed: int = 0, config: dict | None = None, index: int = 0,
         text: str | None = None, lr: float = 0.03, apply: bool = False, allow_download: bool = False) -> dict:
    """The backward pass on the example being looked at. With `apply`, also take the step and return
    the preview of the model as it is after it."""
    if not dataset or not dataset.get("id"):
        raise ValueError("Pick a dataset first.")
    data = preview._prepared(dataset, allow_download)
    cfg = {**trainer.DEFAULT_CONFIG, **{k: v for k, v in (config or {}).items() if k in ("lr", "batch_size", "optimizer", "weight_decay")}}
    s = live._session(sid, live._key(graph, dataset, seed, cfg), graph, data, seed, cfg)
    if s.model is None:
        return {"can": False, "reason": s.reason or "The model isn't complete yet."}
    x_raw, y, real, index, tokens = preview.example(data, index, text)
    task, kind = data.info["task"], data.spec["kind"]
    if task == "classification" and int(y) < 0:
        return {"can": False, "reason": "This is your own sentence, so there's no right answer to learn from. Pick a dataset example."}
    lr = float(min(1.0, max(1e-5, lr)))
    seq_len = int(data.spec["context"]) if kind in ("text", "sentences") else None

    with s.lock:
        model = s.model
        dev = next((p.device for p in model.parameters()), torch.device("cpu"))
        x = data.prep(x_raw.unsqueeze(0).to(dev))
        if x.is_floating_point():
            x = x.detach().clone().requires_grad_(True)
        yd = y.to(dev)
        model.eval()  # as the pictures were made: Dropout off, Batch Norm with its running numbers
        model.zero_grad(set_to_none=True)
        env: dict[str, torch.Tensor] = {"x": x}
        with torch.enable_grad():
            for st in s.steps:
                if st.module is None or any(i not in env for i in st.inputs):
                    continue
                out = st.module(*[env[i] for i in st.inputs])
                if out.requires_grad:
                    out.retain_grad()
                env[st.name] = out
            final = env.get(model.output)
            if final is None:
                return {"can": False, "reason": "The model isn't complete yet."}
            loss = _loss(final, yd, task, real)
            loss.backward()

        nodes: dict[str, dict] = {}
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        total = math.sqrt(sum(float(g.pow(2).sum()) for g in grads)) if grads else 0.0
        scale = min(1.0, CAP / total) if total > 0 else 1.0
        for st in s.steps:
            out = env.get(st.name)
            if out is None or out.grad is None:
                continue
            g = (-out.grad[0]).detach().float().cpu().numpy()
            entry = {"push": _pushed(g, real, seq_len, tokens), "blame": preview._r(float(np.sqrt((g ** 2).sum())), 5)}
            if st.type in ("ReLU", "ReLU6", "LeakyReLU"):
                entry["off"] = preview._r(float((out.detach() <= 0).float().mean()), 3)
            w = _weights(st, data, scale, lr)
            if w:
                entry["weights"] = w
            nodes[st.node_id] = entry
        in_node = next((n["id"] for n in graph.get("nodes", []) if n["type"] == "Input"), None)
        out_node = next((n["id"] for n in graph.get("nodes", []) if n["type"] == "Output"), None)
        order = [st.node_id for st in reversed(s.steps) if st.node_id in nodes]
        inp = _input_push(x, x_raw, data)
        if inp and in_node:
            nodes[in_node] = {"input_push": inp, "blame": preview._r(float(x.grad.norm()), 5)}
            order.append(in_node)
        answer = _answer(final, yd, data, real)
        res = {"can": True, "loss": preview._r(float(loss.detach()), 5), "answer": answer, "nodes": nodes, "order": order,
               "output": out_node, "lr": lr, "capped": scale < 1.0, "index": index, "applied": False}

        if apply:
            before = live._measure(s, data) if s.history else None
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-lr * scale)
            model.zero_grad(set_to_none=True)
            s.step += 1
            point = live._measure(s, data)
            s.history.append(point)
            model.eval()
            with torch.no_grad():
                after = _answer(model(x.detach()), yd, data, real)
            model.train()
            res.update(applied=True, after=after, right_before=_right_p(answer), right_after=_right_p(after),
                       score_before=(before or {}).get("acc"), score_after=point.get("acc"),
                       loss_before=(before or {}).get("loss"), loss_after=point.get("loss"))
            res["preview"] = preview.run(graph, dataset, index, seed, text, allow_download, compiled=(s.ok, s.steps))
            res["preview"]["live"] = live._live_info(s, data, cfg, 0)
        else:
            model.zero_grad(set_to_none=True)
            model.train()
    return res
