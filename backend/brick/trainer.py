"""Background training runs with live metrics."""

from __future__ import annotations

import base64
import io
import math
import shutil
import threading
import time
import traceback

import numpy as np
import torch
from torch import nn

from . import datasets, preprocess
from .graph import CompileError, build_model
from .store import RUNS, new_id, read_json, write_json

DEFAULT_CONFIG = {
    "epochs": 10,
    "batch_size": 64,
    "lr": 0.001,
    "optimizer": "adam",
    "weight_decay": 0.0,
    "scheduler": "none",
    "device": "auto",
    "data_fraction": 1.0,
    "val_split": 0.2,
    "augment": False,
    "clip_grad": 0.0,
    "seed": 0,
}


def available_devices() -> list[str]:
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        devs.append("mps")
    return devs


def pick_device(choice: str, kind: str, n_params: int) -> torch.device:
    devs = available_devices()
    if choice != "auto":
        if choice not in devs:
            raise ValueError(f"Device '{choice}' isn't available on this machine (have: {', '.join(devs)}).")
        return torch.device(choice)
    # small tabular/vector models train faster on CPU than paying GPU launch overhead
    if kind in ("vector", "tabular") and n_params < 2_000_000:
        return torch.device("cpu")
    if "cuda" in devs:
        return torch.device("cuda")
    if "mps" in devs:
        return torch.device("mps")
    return torch.device("cpu")


class Run:
    def __init__(self, project: dict, graph: dict, dataset: dict, config: dict):
        self.id = new_id()
        self.dir = RUNS / self.id
        self.dir.mkdir(parents=True)
        self.project_id = project.get("id")
        self.project_name = project.get("name", "Untitled")
        self.graph = graph
        self.dataset = dataset
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.status = "queued"
        self.error: str | None = None
        self.created = time.time()
        self.finished: float | None = None
        self.epoch = 0
        self.progress = 0.0
        self.metrics: list[dict] = []
        self.steps: list[dict] = []
        self.logs: list[dict] = []
        self.insights: dict = {}
        self.info: dict = {}
        self.device = ""
        self.params = 0
        self.best: dict | None = None
        self.throughput = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._safe_train, daemon=True, name=f"run-{self.id}")
        write_json(self.dir / "graph.json", graph)

    # ------------------------------------------------------------ public state
    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def log(self, msg: str, level: str = "info") -> None:
        self.logs.append({"t": time.time(), "msg": msg, "level": level})

    def summary(self) -> dict:
        return {
            "id": self.id, "project_id": self.project_id, "project_name": self.project_name, "status": self.status,
            "created": self.created, "finished": self.finished, "epoch": self.epoch, "epochs": self.config["epochs"],
            "progress": self.progress, "best": self.best, "dataset": self.dataset, "dataset_name": self.info.get("name"),
            "task": self.info.get("task"), "device": self.device, "params": self.params, "error": self.error,
            "config": self.config,
        }

    def state(self, since_step: int = 0, since_log: int = 0) -> dict:
        return {
            **self.summary(),
            "metrics": self.metrics,
            "steps": self.steps[since_step:], "steps_total": len(self.steps),
            "logs": self.logs[since_log:], "logs_total": len(self.logs),
            "insights": self.insights, "throughput": self.throughput, "info": self.info,
        }

    def persist(self) -> None:
        write_json(self.dir / "run.json", {**self.state(), "graph": None})

    # ------------------------------------------------------------ training
    def _safe_train(self) -> None:
        try:
            self._train()
        except CompileError as e:
            self.status, self.error = "failed", "The model has errors: " + str(e)
            self.log(self.error, "error")
        except Exception as e:  # surface anything to the UI instead of dying silently
            self.status, self.error = "failed", f"{type(e).__name__}: {e}"
            self.log(self.error, "error")
            self.log(traceback.format_exc(limit=4), "debug")
        finally:
            self.finished = time.time()
            self.persist()

    def _train(self) -> None:
        cfg = self.config
        torch.manual_seed(int(cfg["seed"]))
        self.status = "preparing"
        self.log("Loading dataset…")
        data = datasets.load(self.dataset, float(cfg["data_fraction"]), float(cfg["val_split"]), int(cfg["seed"]), log=self.log)
        self.info = data.info
        task = data.info["task"]
        expected = tuple(data.info["output_shape"])
        model, analysis, _ = build_model(self.graph, tuple(data.info["input_shape"]), data.info["input_dtype"], expected)
        self.params = analysis.total_params
        device = pick_device(cfg["device"], data.info["kind"], self.params)
        self.device = device.type
        model.to(device)
        write_json(self.dir / "spec.json", {**data.spec, "input_shape": data.info["input_shape"],
                                             "input_dtype": data.info["input_dtype"], "output_shape": list(expected)})
        self.log(f"{len(data.x_train):,} training / {len(data.x_val):,} validation examples · "
                 f"{self.params:,} parameters · training on {device.type.upper()}")

        xtr, ytr = data.x_train.to(device), data.y_train.to(device)
        xva, yva = data.x_val.to(device), data.y_val.to(device)
        bs = max(1, int(cfg["batch_size"]))
        epochs = max(1, int(cfg["epochs"]))
        n = len(xtr)
        steps_per_epoch = math.ceil(n / bs)
        opt = _optimizer(cfg, model.parameters())
        sched = None
        if cfg["scheduler"] == "cosine":
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
        elif cfg["scheduler"] == "step":
            sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, epochs // 3) * steps_per_epoch, gamma=0.3)
        loss_fn = _loss_fn(task)
        clip = float(cfg["clip_grad"] or 0)
        augment = bool(cfg["augment"]) and data.info["kind"] == "image"
        record_every = max(1, steps_per_epoch // 25)
        best_val = float("inf")
        best_state = None
        global_step = 0
        self.status = "running"
        self._update_insights(model, data, device, task)

        for epoch in range(1, epochs + 1):
            if self._stop.is_set():
                break
            model.train()
            t0 = time.time()
            perm = torch.randperm(n, device=device)
            tot_loss = torch.zeros((), device=device)
            tot_correct = torch.zeros((), device=device)
            win_loss = torch.zeros((), device=device)
            win_n = 0
            seen = 0
            for i in range(steps_per_epoch):
                if self._stop.is_set():
                    break
                idx = perm[i * bs:(i + 1) * bs]
                xb, yb = data.prep(xtr[idx]), ytr[idx]
                if augment:
                    xb = _augment(xb)
                out = model(xb)
                loss = loss_fn(out, yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step()
                if sched:
                    sched.step()
                d = loss.detach()
                tot_loss += d * len(idx)
                win_loss += d
                win_n += 1
                if task != "regression":
                    tot_correct += _correct(out.detach(), yb)
                seen += len(idx)
                global_step += 1
                if global_step % record_every == 0:
                    self.steps.append({"step": global_step, "epoch": round(epoch - 1 + (i + 1) / steps_per_epoch, 4),
                                       "loss": float(win_loss / win_n)})
                    win_loss.zero_()
                    win_n = 0
                    self.progress = ((epoch - 1) * steps_per_epoch + i + 1) / (epochs * steps_per_epoch)
            if seen == 0:
                break
            if not math.isfinite(float(tot_loss)):
                raise RuntimeError("Training diverged (loss became NaN/inf). Try a lower learning rate.")
            dt = time.time() - t0
            self.throughput = seen / max(dt, 1e-6)
            val = _evaluate(model, data, xva, yva, loss_fn, task, _eval_batch(data, bs))
            m = {"epoch": epoch, "train_loss": float(tot_loss) / seen, "val_loss": val["loss"], "time": dt,
                 "lr": opt.param_groups[0]["lr"]}
            if task != "regression":
                m["train_acc"] = float(tot_correct) / seen
                m["val_acc"] = val["acc"]
            else:
                m["val_mae"] = val["mae"]
            if task == "next_token":
                m["val_ppl"] = math.exp(min(val["loss"], 50))
            self.metrics.append(m)
            self.epoch = epoch
            self.progress = epoch / epochs
            if val["loss"] < best_val:
                best_val = val["loss"]
                best_state = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
                self.best = {k: v for k, v in m.items() if k != "lr"}
            msg = f"Epoch {epoch}/{epochs} · loss {m['train_loss']:.4f} · val loss {m['val_loss']:.4f}"
            if task == "classification":
                msg += f" · val accuracy {m['val_acc'] * 100:.1f}%"
            elif task == "next_token":
                unit = "word-piece" if data.spec.get("tokenizer") else "character"
                msg += f" · perplexity {m['val_ppl']:.2f} · next-{unit} accuracy {m['val_acc'] * 100:.1f}%"
            else:
                msg += f" · val MAE {self._denorm_mae(m['val_mae'], data.spec):.4g}"
            self.log(msg + f" · {dt:.1f}s")
            self._update_insights(model, data, device, task)
            self.persist()

        stopped = self._stop.is_set()
        if best_state is None:
            self.status = "stopped" if stopped else "failed"
            self.error = None if stopped else "No epoch finished."
            self.log("Stopped before the first epoch finished — nothing saved." if stopped else "No epoch finished.", "warn")
            return
        torch.save(best_state, self.dir / "model.pt")
        model.load_state_dict(best_state)
        self._update_insights(model, data, device, task, final=True)
        self.status = "stopped" if stopped else "completed"
        self.log(("Stopped early. " if stopped else "Done! ") +
                 f"Saved the best checkpoint (epoch {self.best['epoch']}). Head to Deploy to use it.", "success")

    def _add_sample(self, model, data, final: bool) -> None:
        """Let the model write a little text, so you can watch it go from gibberish to words."""
        prompt = data.spec.get("prompt", "")
        rng = torch.Generator().manual_seed(1234)  # same dice every epoch: samples differ only by what was learned
        text = preprocess.generate(model, data.spec, prompt, max_new_tokens=240, temperature=0.8, generator=rng)
        epoch = self.best["epoch"] if final and self.best else self.epoch
        samples = [s for s in self.insights.get("samples", []) if s["epoch"] != epoch and not (final and s.get("best"))]
        samples.append({"epoch": epoch, "prompt": prompt, "text": text, "best": final})
        self.insights["samples"] = sorted(samples, key=lambda s: s["epoch"])

    @staticmethod
    def _denorm_mae(mae: float, spec: dict) -> float:
        std = spec.get("target_std")
        return mae * (std[0] if std else 1.0)

    # ------------------------------------------------------------ insights for the UI
    def _update_insights(self, model, data, device, task, final: bool = False) -> None:
        try:
            model.eval()
            with torch.no_grad():
                if data.info["kind"] == "vector" and task == "classification" and tuple(data.info["input_shape"]) == (2,):
                    self.insights["boundary"] = _boundary(model, data, device)
                if task == "next_token":
                    self._add_sample(model, data, final)
                    return
                if final:
                    if task == "classification":
                        self.insights["confusion"] = _confusion(model, data, device)
                        if data.info["kind"] == "image":
                            self.insights["gallery"] = _gallery(model, data, device)
                    else:
                        self.insights["pred_vs_actual"] = _pred_vs_actual(model, data, device)
        except Exception as e:  # insights are a bonus; never fail a run over them
            self.log(f"(Couldn't compute visual insights: {e})", "debug")
        finally:
            model.train()


def _optimizer(cfg, params):
    lr, wd = float(cfg["lr"]), float(cfg["weight_decay"] or 0)
    name = cfg["optimizer"]
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd or 0.01)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, weight_decay=wd)
    return torch.optim.Adam(params, lr=lr, weight_decay=wd)


def _augment(xb: torch.Tensor) -> torch.Tensor:
    """Random horizontal flips + a small random shift (same shift for the whole batch)."""
    flip = torch.rand(xb.shape[0], 1, 1, 1, device=xb.device) < 0.5
    xb = torch.where(flip, xb.flip(-1), xb)
    pad = max(1, xb.shape[-1] // 8)
    dx, dy = np.random.randint(-pad, pad + 1, size=2)
    return torch.roll(xb, shifts=(int(dy), int(dx)), dims=(-2, -1))


def _eval_batch(data, bs: int) -> int:
    """How many examples to push through at once when only predicting: fewer for big inputs, such as
    photos scaled up for a downloaded model, so they fit in memory."""
    big = int(np.prod(data.info["input_shape"])) > 3 * 64 * 64
    return max(bs, 64) if big else max(bs, 512)


def _batches(n: int, bs: int):
    for i in range(0, n, bs):
        yield slice(i, min(n, i + bs))


def _predict_all(model, data, x, bs=None):
    bs = bs or _eval_batch(data, 128)
    outs = [model(data.prep(x[s])) for s in _batches(len(x), bs)]
    return torch.cat(outs)


def _loss_fn(task: str):
    if task == "regression":
        return nn.MSELoss()
    if task == "next_token":
        # one prediction per position: [batch, length, vocab] vs [batch, length]
        ce = nn.CrossEntropyLoss()
        return lambda out, y: ce(out.reshape(-1, out.shape[-1]), y.reshape(-1))
    return nn.CrossEntropyLoss()


def _correct(out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Number of examples right (for sequences: the fraction of positions right, summed per example)."""
    hit = (out.argmax(-1) == y).float()
    return hit.reshape(hit.shape[0], -1).mean(1).sum()


def _evaluate(model, data, x, y, loss_fn, task, bs) -> dict:
    model.eval()
    tot, correct, mae = 0.0, 0.0, 0.0
    with torch.no_grad():
        for s in _batches(len(x), bs):
            out = model(data.prep(x[s]))
            yb = y[s]
            tot += float(loss_fn(out, yb)) * len(yb)
            if task != "regression":
                correct += float(_correct(out, yb))
            else:
                mae += float((out - yb).abs().mean()) * len(yb)
    model.train()
    n = max(1, len(x))
    return {"loss": tot / n, "acc": correct / n, "mae": mae / n}


def _boundary(model, data, device, res: int = 64) -> dict:
    x = data.x_val.numpy() if len(data.x_val) > 200 else np.concatenate([data.x_train.numpy(), data.x_val.numpy()])
    lo, hi = x.min(0) - 0.3, x.max(0) + 0.3
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], res), np.linspace(lo[1], hi[1], res))
    grid = torch.tensor(np.stack([gx.ravel(), gy.ravel()], 1), dtype=torch.float32, device=device)
    probs = torch.softmax(model(grid), -1).cpu()
    conf, cls = probs.max(-1)
    pts = data.x_val[:600]
    return {"res": res, "extent": [float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])],
            "cls": cls.tolist(), "conf": [round(float(c), 3) for c in conf],
            "points": [[round(float(a), 3), round(float(b), 3), int(c)] for (a, b), c in zip(pts.tolist(), data.y_val[:600].tolist())]}


def _confusion(model, data, device) -> dict:
    k = len(data.info["class_names"])
    if k > 30:
        return {}
    x, y = data.x_val[:20000].to(device), data.y_val[:20000]
    pred = _predict_all(model, data, x).argmax(-1).cpu()
    m = torch.zeros(k, k, dtype=torch.long)
    m.index_put_((y, pred), torch.ones_like(y), accumulate=True)
    return {"labels": data.info["class_names"], "matrix": m.tolist()}


def _gallery(model, data, device, n: int = 24) -> list[dict]:
    from PIL import Image

    g = torch.Generator().manual_seed(1)
    idx = torch.randperm(len(data.x_val), generator=g)[:n]
    x = data.x_val[idx]
    probs = torch.softmax(model(data.prep(x.to(device))), -1).cpu()
    names = data.info["class_names"]
    items = []
    for img, p, t in zip(x, probs, data.y_val[idx]):
        arr = img.numpy()
        pil = Image.fromarray(arr[0], "L") if arr.shape[0] == 1 else Image.fromarray(arr.transpose(1, 2, 0), "RGB")
        if pil.width < 64:
            pil = pil.resize((64, 64 * pil.height // pil.width), Image.NEAREST)
        buf = io.BytesIO()
        pil.save(buf, "PNG")
        c = int(p.argmax())
        items.append({"img": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
                      "pred": names[c], "true": names[int(t)], "conf": round(float(p[c]), 3)})
    return items


def _pred_vs_actual(model, data, device, n: int = 300) -> dict:
    x, y = data.x_val[:n].to(device), data.y_val[:n]
    pred = _predict_all(model, data, x).cpu()
    mean, std = data.spec.get("target_mean"), data.spec.get("target_std")
    if mean is not None:
        pred = pred * torch.tensor(std) + torch.tensor(mean)
        y = y * torch.tensor(std) + torch.tensor(mean)
    return {"pred": [round(float(v), 4) for v in pred[:, 0]], "actual": [round(float(v), 4) for v in y[:, 0]]}


# ---------------------------------------------------------------- registry
class RunManager:
    def __init__(self):
        self.active: dict[str, Run] = {}
        self.lock = threading.Lock()

    def start(self, project: dict, graph: dict, dataset: dict, config: dict) -> Run:
        run = Run(project, graph, dataset, config)
        with self.lock:
            self.active[run.id] = run
        run.persist()
        run.start()
        return run

    def get_state(self, run_id: str, since_step: int = 0, since_log: int = 0) -> dict | None:
        run = self.active.get(run_id)
        if run:
            return run.state(since_step, since_log)
        d = read_json(RUNS / run_id / "run.json")
        if not d:
            return None
        if d.get("status") in ("queued", "preparing", "running"):
            d["status"] = "stopped"  # server restarted mid-run
        d["steps"] = d.get("steps", [])[since_step:]
        d["logs"] = d.get("logs", [])[since_log:]
        return d

    def list(self, project_id: str | None = None) -> list[dict]:
        out = {}
        for p in RUNS.glob("*/run.json"):
            d = read_json(p)
            if not d:
                continue
            for k in ("metrics", "steps", "logs", "insights"):
                d.pop(k, None)
            if d.get("status") in ("queued", "preparing", "running") and d["id"] not in self.active:
                d["status"] = "stopped"
            out[d["id"]] = d
        for rid, run in self.active.items():
            out[rid] = run.summary()
        runs = [r for r in out.values() if not project_id or r.get("project_id") == project_id]
        return sorted(runs, key=lambda r: r.get("created") or 0, reverse=True)

    def stop(self, run_id: str) -> bool:
        run = self.active.get(run_id)
        if run:
            run.stop()
            return True
        return False

    def delete(self, run_id: str) -> None:
        self.stop(run_id)
        self.active.pop(run_id, None)
        shutil.rmtree(RUNS / run_id, ignore_errors=True)


manager = RunManager()
