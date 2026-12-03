"""Watch it learn: train the model right in the editor, a few steps per request, and answer
each request with the same pictures as the preview. Every brick's picture then changes as
the model learns, so the builder sees *what* it learns, not just a falling loss curve.

A session belongs to one open editor. It keeps the model and its optimizer between requests;
when the model or the dataset changes, the session starts over from random weights (the same
ones the preview shows, since both use the per-brick seed).
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import torch

from . import hub, preview, trainer
from .graph import GraphModule, compile_graph
from .layers import fmt

BUDGET_S = 0.3       # most time one request may spend training
MAX_STEPS = 500      # most steps one request may ask for
MAX_SESSIONS = 8     # (a race uses two)
MAX_WEIGHTS = 400_000_000  # weights kept in memory across sessions (downloaded models are big)
WHY_WHILE_LEARNING = 20_000_000  # bigger models (or bigger photos) explain their guess only while paused: it costs as much as a step
HISTORY = 240        # points kept for the learning curve
MISTAKES_SHOWN = 12  # wrong examples listed


@dataclass
class Session:
    key: str
    ok: bool
    steps: list
    model: GraphModule | None
    reason: str | None = None
    opt: torch.optim.Optimizer | None = None
    loss_fn: object = None
    gen: torch.Generator | None = None
    device: torch.device = torch.device("cpu")
    batch_size: int = 64
    step: int = 0
    seconds: float = 0.0
    history: list[dict] = field(default_factory=list)
    mistakes: dict | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    moved: bool = False        # on its training device yet (a model is looked at on the CPU until it first learns)
    measured_at: float = 0.0   # when the score was last measured, and how long that took
    measure_s: float = 0.0


_sessions: OrderedDict[str, Session] = OrderedDict()
_lock = threading.Lock()


def _key(graph: dict, dataset: dict, seed: int, cfg: dict) -> str:
    """What the learning depends on. Moving a brick doesn't count, except where it changes the
    order of a merge's inputs."""
    nodes = sorted((n["id"], n.get("type"), json.dumps(n.get("params") or {}, sort_keys=True), n.get("pretrained") or "")
                   for n in graph.get("nodes", []))
    pos = {n["id"]: (n.get("position") or {}).get("x", 0) for n in graph.get("nodes", [])}
    incoming: dict[str, list[str]] = {}
    for e in graph.get("edges", []):
        incoming.setdefault(e.get("target"), []).append(e.get("source"))
    edges = sorted((t, sorted(srcs, key=lambda s: (pos.get(s, 0), s))) for t, srcs in incoming.items() if t)
    return json.dumps([nodes, edges, dataset, seed, cfg], sort_keys=True, default=str)


def _why_not(an) -> str:
    if an.issues:
        return an.issues[0]
    errs = [r.error for r in an.nodes.values() if r.error]
    return errs[0] if errs else "The model isn't complete yet."


def _build(key: str, graph: dict, data, seed: int, cfg: dict) -> Session:
    info = data.info
    with torch.random.fork_rng(devices=[]):
        gm, an, steps = compile_graph(graph, tuple(info["input_shape"]), info["input_dtype"], device="cpu", seed=seed)
    if gm is None:
        return Session(key, an.ok, steps, None, reason=_why_not(an))
    want = tuple(info["output_shape"])
    if tuple(an.output_shape or ()) != want:  # it can still be looked at, but not learn from this data
        got = tuple(an.output_shape or ())
        own = hub.own_labels(graph, got[-1]) if len(got) == 1 else None
        if own:
            reason = (f"it still answers with {own[1]}'s own {len(own[0]):,} labels, and {info['name']} has "
                      f"{want[-1]}. Set the last Linear to {want[-1]} units: only that brick starts fresh, the rest "
                      f"keeps what it learned.")
        else:
            reason = (f"the dataset needs an output of {fmt(want)} but the model produces {fmt(got)}. Adjust the "
                      f"last layer (e.g. a Linear with {want[-1]} units).")
        return Session(key, True, steps, None, reason=reason)
    device = trainer.pick_device("auto", info["kind"], an.total_params)
    # big photos: stays on the CPU until it first learns. Looking is quick there, while the GPU first needs
    # many seconds to warm up for a deep conv net on big pictures
    later = _big_input(data) and device.type != "cpu"
    if not later:
        gm.to(device)
    gen = torch.Generator().manual_seed(seed)
    return Session(key, True, steps, gm, opt=trainer._optimizer(cfg, gm.parameters()),
                   loss_fn=trainer._loss_fn(info["task"]), gen=gen, device=device,
                   batch_size=max(1, min(256, int(cfg["batch_size"]))), moved=not later)


def _session(sid: str, key: str, graph: dict, data, seed: int, cfg: dict) -> Session:
    with _lock:
        s = _sessions.get(sid)
        if s is not None and s.key == key:
            _sessions.move_to_end(sid)
            return s
        pinned = _sessions.get(sid + ":A")
        if pinned is not None and pinned.key == key and not sid.endswith(":A"):
            # the builder went back to the pinned model A: carry on with what A has learned
            _sessions[sid] = _sessions.pop(sid + ":A")
            return pinned
    s = _build(key, graph, data, seed, cfg)
    with _lock:
        _sessions[sid] = s
        _sessions.move_to_end(sid)
        _trim(sid)
    return s


def _weights(s: Session) -> int:
    return sum(p.numel() for st in s.steps if st.module is not None for p in st.module.parameters())


def _trim(sid: str) -> None:
    """Forget the least recently used sessions beyond the count, or beyond the memory they may use,
    but never the one in use or its racing partner."""
    keep = {sid, sid + ":A", sid.removesuffix(":A")}
    gone = False
    while True:
        old = [k for k in _sessions if k not in keep]
        if not old or (len(_sessions) <= MAX_SESSIONS and sum(_weights(s) for s in _sessions.values()) <= MAX_WEIGHTS):
            break
        _sessions.pop(old[0])
        gone = True
    if gone and torch.backends.mps.is_available():
        torch.mps.empty_cache()  # hand the freed memory back, so the rest of the computer gets it


def _train(s: Session, data, n: int, budget: float | None = BUDGET_S) -> int:
    if not s.moved:
        s.model.to(s.device)  # the optimizer holds the same parameters, now on the device
        s.moved, s.measure_s = True, 0.0  # measure again soon: on the device it's much quicker
    s.model.train()
    xtr, ytr = data.x_train, data.y_train
    done, t0 = 0, time.perf_counter()
    while done < n and (done == 0 or budget is None or time.perf_counter() - t0 < budget):
        idx = torch.randint(len(xtr), (min(s.batch_size, len(xtr)),), generator=s.gen)
        xb, yb = data.prep(xtr[idx].to(s.device)), ytr[idx].to(s.device)
        loss = s.loss_fn(s.model(xb), yb)
        s.opt.zero_grad(set_to_none=True)
        loss.backward()
        s.opt.step()
        done += 1
    if s.device.type == "mps":
        torch.mps.synchronize()
    s.seconds += time.perf_counter() - t0
    s.step += done
    return done


def _thumb(data, i: int) -> dict:
    """A small picture of held-out example i, enough to recognize it in a list."""
    spec = data.spec
    x = data.x_val[i]
    if spec.get("kind") == "image":
        a = x.numpy().astype(np.uint8)
        k = max(1, math.ceil(max(a.shape[1:]) / 32))
        a = a[:, ::k, ::k]
        return {"kind": "image", "channels": a.shape[0], "h": a.shape[1], "w": a.shape[2],
                "data": preview._b64(a.transpose(1, 2, 0))}
    d = preview._describe_example(data, x, data.y_val[i])
    if d["kind"] == "sentence":
        return {"kind": "text", "text": d["text"][:80]}
    if d["kind"] == "tabular":
        return {"kind": "text", "text": ", ".join(f"{f['name']} {f['value']}" for f in d["fields"][:3])}
    if d["kind"] == "point":
        return {"kind": "text", "text": f"x {d['values'][0]:.2f}, y {d['values'][1]:.2f}"}
    if d["kind"] == "series":
        return {"kind": "series", "values": d["values"][-64:]}
    return {"kind": "text", "text": ""}


def _mistakes(data, out: torch.Tensor, y: torch.Tensor) -> dict | None:
    """The held-out examples it gets wrong, the most confident mistakes first (or, for numbers, the
    biggest misses)."""
    task, spec = data.info["task"], data.spec
    n = len(y)
    if task == "classification" and out.ndim == 2:
        names = data.info.get("class_names") or []
        p = torch.softmax(out.float(), -1).cpu()
        conf, guess = p.max(-1)
        yc = y.cpu()
        wrong = (guess != yc).nonzero().flatten()
        order = wrong[conf[wrong].argsort(descending=True)][:MISTAKES_SHOWN].tolist()
        label = lambda k: names[k] if k < len(names) else str(k)  # noqa: E731
        items = [{"index": i, "guess": label(int(guess[i])), "sure": round(float(conf[i]), 3),
                  "answer": label(int(yc[i])), "thumb": _thumb(data, i)} for i in order]
        return {"kind": "wrong", "count": int(len(wrong)), "total": n, "items": items}
    if task == "regression":
        pred = out.float().reshape(n, -1)[:, 0].cpu().numpy().astype(np.float64)
        true = y.float().reshape(n, -1)[:, 0].cpu().numpy().astype(np.float64)
        if spec.get("target_mean") is not None:
            mean, std = np.asarray(spec["target_mean"]).reshape(-1)[0], np.asarray(spec["target_std"]).reshape(-1)[0]
            pred, true = pred * std + mean, true * std + mean
        err = np.abs(pred - true)
        order = np.argsort(-err)[:MISTAKES_SHOWN].tolist()
        items = [{"index": int(i), "guess": round(float(pred[i]), 4), "answer": round(float(true[i]), 4),
                  "off": round(float(err[i]), 4), "thumb": _thumb(data, int(i))} for i in order]
        return {"kind": "misses", "count": n, "total": n, "typical": round(float(np.median(err)), 4), "items": items}
    return None


def _measure(s: Session, data) -> dict:
    """Loss and accuracy on the same held-out examples every time, so the curve is comparable."""
    kind, task = data.info["kind"], data.info["task"]
    big = _big_input(data)
    n = min(len(data.x_val), 32 if kind == "text" else 128 if kind == "sentences" else (48 if s.moved else 24) if big
            else 256 if kind == "image" else 512)
    dev = s.device if s.moved else torch.device("cpu")
    t0 = time.perf_counter()
    s.model.eval()
    with torch.no_grad():
        chunk = 16 if big else n  # big pictures in small batches, so they don't crowd the memory
        out = torch.cat([s.model(data.prep(data.x_val[i:min(i + chunk, n)].to(dev))) for i in range(0, n, chunk)])
        y = data.y_val[:n].to(dev)
        loss = float(s.loss_fn(out, y))
        acc = None if task == "regression" else float(trainer._correct(out, y)) / max(1, n)
        s.mistakes = _mistakes(data, out, y)
    s.model.train()
    s.measured_at, s.measure_s = time.perf_counter(), time.perf_counter() - t0
    return {"step": s.step, "loss": round(loss, 4) if math.isfinite(loss) else None,
            "acc": round(acc, 4) if acc is not None else None}


def _live_info(s: Session, data, cfg: dict, trained: int) -> dict:
    task = data.info["task"]
    classes = len(data.info.get("class_names") or []) if task == "classification" else 0
    vocab = len(data.spec.get("vocab") or []) if task == "next_token" else 0
    return {
        "can_learn": s.model is not None and not (s.history and s.history[-1]["loss"] is None),
        "reason": s.reason, "step": s.step, "trained": trained, "history": s.history,
        "batch_size": s.batch_size, "train_size": len(data.x_train), "device": s.device.type,
        "examples_seen": s.step * s.batch_size, "seconds": round(s.seconds, 2),
        "chance": (1 / classes) if classes else (1 / vocab) if vocab else None,
        "lr": cfg["lr"], "mistakes": s.mistakes,
    }


def _big_input(data) -> bool:
    """Photos scaled up for a downloaded model: every pass through the model costs a lot more."""
    return int(np.prod(data.info["input_shape"])) > 3 * 64 * 64


def _advance(s: Session, data, steps: int, exact: bool = False) -> int:
    """Train, then record where it stands. With `exact`, train exactly `steps` (no time limit), so a
    racing pair stays in step. Measuring a big model is slow, so it's measured at most a quarter of
    the time, and at least every 3 seconds (racing pairs always, so their curves line up)."""
    trained = 0
    if steps > 0 and s.model is not None:
        if exact:
            trained = _train(s, data, steps, budget=None)
        else:
            trained = _train(s, data, min(int(steps), MAX_STEPS))
        if not exact and s.history and time.perf_counter() - s.measured_at < min(3 * s.measure_s, 3.0):
            return trained
        point = _measure(s, data)
        if point["loss"] is None:  # blew up: the learning rate is too high for this model
            s.reason = "The numbers blew up (the loss became infinite). Try a smaller learning rate on the Train tab."
        s.history.append(point)
        if len(s.history) > HISTORY:
            s.history = s.history[::2]
    elif s.model is not None and not s.history:
        s.history.append(_measure(s, data))  # where it starts: random (or downloaded) weights
    return trained


def step(sid: str, graph: dict, dataset: dict, seed: int = 0, steps: int = 0, config: dict | None = None,
         index: int = 0, text: str | None = None, allow_download: bool = False, race: dict | None = None) -> dict:
    """Train `steps` more steps (0 = just look), then show one example flowing through the model as it is now.

    With `race` (another graph, "A"), that model learns alongside this one ("B"): same starting
    weights for every brick they share, same batches, same number of steps. If they get out of
    step (A was just pinned, or B was just changed), both start over together."""
    if not dataset or not dataset.get("id"):
        raise ValueError("Pick a dataset first.")
    data = preview._prepared(dataset, allow_download)
    cfg = {**trainer.DEFAULT_CONFIG, **{k: v for k, v in (config or {}).items() if k in ("lr", "batch_size", "optimizer", "weight_decay")}}
    key = _key(graph, dataset, seed, cfg)
    s = _session(sid, key, graph, data, seed, cfg)
    a = None
    if race and race.get("nodes"):
        akey = _key(race, dataset, seed, cfg)
        a = _session(sid + ":A", akey, race, data, seed, cfg)
        if a.step != s.step:  # start the race over, together
            s = _restart(sid, key, graph, data, seed, cfg)
            a = _restart(sid + ":A", akey, race, data, seed, cfg)
    with s.lock:
        trained = _advance(s, data, steps)
        why = steps == 0 or (_weights(s) <= WHY_WHILE_LEARNING and not _big_input(data))
        out = preview.run(graph, dataset, index, seed, text, allow_download, compiled=(s.ok, s.steps), why=why)
        out["live"] = _live_info(s, data, cfg, trained)
    if a is not None:
        with a.lock:
            _advance(a, data, trained if s.model is not None else steps, exact=True)
            other = preview.run(race, dataset, index, seed, text, allow_download, compiled=(a.ok, a.steps))
            out_node = next((n["id"] for n in race.get("nodes", []) if n.get("type") == "Output"), None)
            out["race"] = {"live": _live_info(a, data, cfg, trained),
                           "prediction": (other["nodes"].get(out_node) or {}).get("prediction") if out_node else None,
                           "plane": (other.get("plane") or {}).get("decision")}
    return out


def _restart(sid: str, key: str, graph: dict, data, seed: int, cfg: dict) -> Session:
    s = _build(key, graph, data, seed, cfg)
    with _lock:
        _sessions[sid] = s
        _trim(sid)
    return s


def forget(sid: str) -> None:
    with _lock:
        _sessions.pop(sid, None)
        _sessions.pop(sid + ":A", None)
