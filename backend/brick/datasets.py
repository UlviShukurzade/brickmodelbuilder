"""Datasets: built-in demos, torchvision image sets, and user uploads (CSV tables,
zips of image folders). Everything is loaded into memory as tensors — small enough
for laptop-scale training and much faster than per-item DataLoaders."""

from __future__ import annotations

import io
import json
import shutil
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from . import preprocess
from . import text as T
from .preprocess import image_to_array, normalize_images
from .store import DATA_DIR

# tokenizers of models downloaded from Hugging Face live with the models
preprocess.TOKENIZER_HOME = DATA_DIR / "models"

DATASET_DIR = DATA_DIR / "datasets"
UPLOAD_DIR = DATA_DIR / "uploads"

FASHION = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
CIFAR = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

BUILTIN: dict[str, dict] = {
    "spirals": dict(name="Spirals", kind="vector", task="classification", input_shape=[2], input_dtype="float",
                    class_names=["red", "green", "blue"], size="3,000 points", download=False, preview="scatter",
                    description="Three interleaved spiral arms. Needs a few hidden layers to untangle — a great first model."),
    "moons": dict(name="Two Moons", kind="vector", task="classification", input_shape=[2], input_dtype="float",
                  class_names=["upper", "lower"], size="2,000 points", download=False, preview="scatter",
                  description="Two interlocking half circles. A small MLP solves it in seconds."),
    "circles": dict(name="Circles", kind="vector", task="classification", input_shape=[2], input_dtype="float",
                    class_names=["outer", "inner"], size="2,000 points", download=False, preview="scatter",
                    description="One ring inside another. Impossible for a straight line, easy with one hidden layer."),
    "sine": dict(name="Sine Forecasting", kind="vector", task="regression", input_shape=[30, 1], input_dtype="float",
                 output_shape=[1], size="4,000 windows", download=False, preview="series",
                 description="Predict the next value of a noisy wave from the last 30 steps. Try an LSTM or GRU."),
    "mnist": dict(name="MNIST Digits", kind="image", task="classification", input_shape=[1, 28, 28], input_dtype="float",
                  class_names=[str(i) for i in range(10)], size="60,000 + 10,000 images", download=True, preview="image",
                  description="Handwritten digits 0–9. The 'hello world' of computer vision. ~12 MB download."),
    "fashion_mnist": dict(name="Fashion-MNIST", kind="image", task="classification", input_shape=[1, 28, 28],
                          input_dtype="float", class_names=FASHION, size="60,000 + 10,000 images", download=True,
                          preview="image", description="Grayscale photos of clothing in 10 categories. Harder than digits. ~30 MB download."),
    "cifar10": dict(name="CIFAR-10", kind="image", task="classification", input_shape=[3, 32, 32], input_dtype="float",
                    class_names=CIFAR, size="50,000 + 10,000 images", download=True, preview="image",
                    description="Small color photos: planes, cars, animals… A real challenge for CNNs. ~170 MB download."),
    "stories": dict(name="Tiny Stories", kind="text", task="next_token", input_dtype="long", size="600,000 characters",
                    download=False, preview="text", prompt="Once upon a time",
                    description="Short, simple made-up children's stories. A tiny GPT learns to write its own in a few minutes."),
    "python_code": dict(name="Python Code", kind="text", task="next_token", input_dtype="long", size="~900,000 characters",
                        download=False, preview="text", prompt="def ",
                        description="Source code from Python's own standard library, read from this computer. "
                                    "The model learns to write Python-looking code."),
    "reviews": dict(name="Short reviews", kind="sentences", task="classification", input_dtype="long",
                    class_names=["negative", "positive"], size="4,000 sentences", download=False, preview="text",
                    prompt="The film was not bad at all.",
                    description="Made-up one-line reviews of films, food and gadgets, half happy and half unhappy. "
                                "Some say \"not bad\" or change their mind after \"but\". For models that read sentences."),
}

DEFAULT_CONTEXT = 64
MAX_TRAIN_WINDOWS = 60_000
MAX_TEXT_CHARS = 20_000_000

IMAGE_STATS = {
    "mnist": ([0.1307], [0.3081], "black"),
    "fashion_mnist": ([0.2860], [0.3530], "black"),
    "cifar10": ([0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616], "white"),
}


@dataclass
class Prepared:
    info: dict
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    spec: dict                                   # preprocessing spec shipped with the model
    prep: Callable[[torch.Tensor], torch.Tensor]  # per-batch transform (on device)


# ---------------------------------------------------------------- catalog & description
def list_datasets() -> list[dict]:
    out = []
    for k, v in BUILTIN.items():
        d = {"id": k, **v}
        if v["kind"] != "text":
            d["output_shape"] = v.get("output_shape") or [len(v["class_names"])]
        d["downloaded"] = (not v["download"]) or _downloaded(k)
        out.append(d)
    for meta in sorted(UPLOAD_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            u = json.loads(meta.read_text())
        except Exception:
            continue
        out.append({"id": f"{u['kind']}:{u['id']}", "name": u["filename"], "kind": u["kind"], "uploaded": True,
                    "description": u.get("summary", ""), "size": u.get("size", ""), "columns": u.get("columns"),
                    "classes": u.get("classes"), "download": False, "downloaded": True})
    return out


def _downloaded(key: str) -> bool:
    folder = {"mnist": "MNIST", "fashion_mnist": "FashionMNIST", "cifar10": "cifar-10-batches-py"}[key]
    return (DATASET_DIR / folder).exists()


def describe(cfg: dict) -> dict:
    """What the model must look like for this dataset: input shape/dtype and output shape."""
    did = cfg.get("id")
    if _is_text(did):
        return _describe_text(cfg)
    if did in BUILTIN and BUILTIN[did]["kind"] == "sentences":
        return _describe_sentences(cfg)
    if did in BUILTIN:
        b = BUILTIN[did]
        shape = b["input_shape"]
        if b["kind"] == "image" and cfg.get("prepare"):  # sized and colored the way a downloaded model expects
            shape = [3, int(cfg["prepare"]["size"]), int(cfg["prepare"]["size"])]
        return {"id": did, "name": b["name"], "kind": b["kind"], "task": b["task"], "input_shape": shape,
                "input_dtype": b["input_dtype"], "output_shape": b.get("output_shape") or [len(b["class_names"])],
                "class_names": b.get("class_names")}
    if did and did.startswith("csv:"):
        return _describe_csv(cfg)
    if did and did.startswith("images:"):
        u = _upload_meta(did.split(":", 1)[1])
        size = int((cfg.get("prepare") or {}).get("size") or cfg.get("image_size") or 64)
        return {"id": did, "name": u["filename"], "kind": "image", "task": "classification", "input_shape": [3, size, size],
                "input_dtype": "float", "output_shape": [len(u["classes"])], "class_names": u["classes"]}
    raise ValueError(f"Unknown dataset '{did}'.")


# ---------------------------------------------------------------- loading
def load(cfg: dict, fraction: float = 1.0, val_split: float = 0.2, seed: int = 0, log=print) -> Prepared:
    did = cfg.get("id")
    rng = np.random.default_rng(seed)
    if did in ("spirals", "moons", "circles"):
        x, y = _make_2d(did, rng)
        return _finish_vector(did, x, y, val_split, fraction, rng, "classification")
    if did == "sine":
        x, y = _make_sine(rng)
        return _finish_vector(did, x, y, val_split, fraction, rng, "regression", standardize_x=False)
    if did in IMAGE_STATS:
        return _load_torchvision(did, fraction, rng, log, cfg.get("prepare"))
    if did in BUILTIN and BUILTIN[did]["kind"] == "sentences":
        return _load_sentences(cfg, val_split, fraction, rng, log)
    if did and did.startswith("csv:"):
        return _load_csv(cfg, val_split, fraction, rng)
    if did and did.startswith("images:"):
        return _load_image_folder(cfg, val_split, fraction, rng, log)
    if _is_text(did):
        return _load_text(cfg, val_split, fraction, rng, log)
    raise ValueError(f"Unknown dataset '{did}'.")


def _split(n: int, val_split: float, rng) -> tuple[np.ndarray, np.ndarray]:
    idx = rng.permutation(n)
    n_val = max(1, int(round(n * val_split)))
    return idx[n_val:], idx[:n_val]


def _subsample(idx: np.ndarray, fraction: float) -> np.ndarray:
    if fraction >= 1:
        return idx
    return idx[: max(1, int(len(idx) * fraction))]


def _make_2d(kind: str, rng) -> tuple[np.ndarray, np.ndarray]:
    if kind == "spirals":
        n, k = 1000, 3
        xs, ys = [], []
        for c in range(k):
            t = np.linspace(0.0, 1.0, n)
            theta = c * 2 * np.pi / k + t * 3.5 * np.pi + rng.normal(0, 0.18, n)
            xs.append(np.stack([t * np.sin(theta), t * np.cos(theta)], 1))
            ys.append(np.full(n, c))
        return np.concatenate(xs).astype(np.float32), np.concatenate(ys)
    n = 1000
    t = rng.uniform(0, np.pi, n)
    if kind == "moons":
        a = np.stack([np.cos(t), np.sin(t)], 1)
        b = np.stack([1 - np.cos(t), 0.5 - np.sin(t)], 1)
        x = np.concatenate([a, b]) + rng.normal(0, 0.1, (2 * n, 2))
    else:
        t = rng.uniform(0, 2 * np.pi, 2 * n)
        r = np.concatenate([np.ones(n), np.full(n, 0.5)])
        x = np.stack([r * np.cos(t), r * np.sin(t)], 1) + rng.normal(0, 0.07, (2 * n, 2))
    y = np.concatenate([np.zeros(n), np.ones(n)])
    return x.astype(np.float32), y.astype(np.int64)


def _make_sine(rng) -> tuple[np.ndarray, np.ndarray]:
    n, L = 4000, 30
    freq = rng.uniform(0.5, 2.0, (n, 1))
    phase = rng.uniform(0, 2 * np.pi, (n, 1))
    amp = rng.uniform(0.5, 1.5, (n, 1))
    t = np.arange(L + 1)[None, :] * 0.2
    s = amp * np.sin(freq * t + phase) + rng.normal(0, 0.03, (n, L + 1))
    return s[:, :L, None].astype(np.float32), s[:, L:].astype(np.float32)


def _finish_vector(did, x, y, val_split, fraction, rng, task, standardize_x=True) -> Prepared:
    info = describe({"id": did})
    tr, va = _split(len(x), val_split, rng)
    tr = _subsample(tr, fraction)
    spec = {"kind": "vector", "task": task, "shape": list(x.shape[1:]), "mean": None, "std": None,
            "class_names": info.get("class_names")}
    if standardize_x:
        mean, std = x[tr].mean(0), x[tr].std(0) + 1e-6
        x = (x - mean) / std
        spec["mean"], spec["std"] = mean.tolist(), std.tolist()
    if task == "regression":
        ym, ys = y[tr].mean(0), y[tr].std(0) + 1e-6
        y = (y - ym) / ys
        spec["target_mean"], spec["target_std"] = ym.tolist(), ys.tolist()
        yt = torch.tensor(y, dtype=torch.float32)
    else:
        yt = torch.tensor(y, dtype=torch.long)
    xt = torch.tensor(x, dtype=torch.float32)
    return Prepared(info, xt[tr], yt[tr], xt[va], yt[va], spec, lambda b: b)


def _load_torchvision(did, fraction, rng, log, prepare: dict | None = None) -> Prepared:
    import torchvision

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    cls = {"mnist": torchvision.datasets.MNIST, "fashion_mnist": torchvision.datasets.FashionMNIST,
           "cifar10": torchvision.datasets.CIFAR10}[did]
    if not _downloaded(did):
        log(f"Downloading {BUILTIN[did]['name']} (first time only)…")
    with _quiet():
        tr = cls(str(DATASET_DIR), train=True, download=True)
        te = cls(str(DATASET_DIR), train=False, download=True)

    def tensors(ds):
        data = ds.data
        x = torch.as_tensor(np.asarray(data), dtype=torch.uint8)
        x = x.unsqueeze(1) if x.ndim == 3 else x.permute(0, 3, 1, 2).contiguous()
        return x, torch.as_tensor(np.asarray(ds.targets), dtype=torch.long)

    xtr, ytr = tensors(tr)
    xva, yva = tensors(te)
    idx = _subsample(rng.permutation(len(xtr)), fraction)
    xtr, ytr = xtr[idx], ytr[idx]
    mean, std, bg = IMAGE_STATS[did]
    info = describe({"id": did, "prepare": prepare})
    spec = {"kind": "image", "task": "classification", "channels": xtr.shape[1], "size": list(xtr.shape[2:]),
            "mean": mean, "std": std, "background": bg, "class_names": info["class_names"]}
    if prepare:  # a downloaded model: its own size and color statistics (the pictures are scaled up per batch)
        spec.update(channels=3, size=[int(prepare["size"])] * 2, mean=list(prepare["mean"]), std=list(prepare["std"]))
    return Prepared(info, xtr, ytr, xva, yva, spec, lambda b: normalize_images(b, spec))


class _quiet:
    """torchvision prints download progress to stdout; keep server logs clean."""

    def __enter__(self):
        import contextlib
        self._ctx = contextlib.redirect_stdout(io.StringIO())
        self._ctx.__enter__()

    def __exit__(self, *a):
        self._ctx.__exit__(*a)


# ---------------------------------------------------------------- uploads
def _upload_meta(uid: str) -> dict:
    p = UPLOAD_DIR / f"{uid}.json"
    if not p.exists():
        raise ValueError("That upload no longer exists — upload the file again.")
    return json.loads(p.read_text())


def save_upload(filename: str, data: bytes) -> dict:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex[:10]
    lower = filename.lower()
    if lower.endswith(".csv") or lower.endswith(".tsv"):
        meta = _ingest_csv(uid, filename, data)
    elif lower.endswith(".txt") or lower.endswith(".md"):
        meta = _ingest_text(uid, filename, data)
    elif lower.endswith(".zip"):
        meta = _ingest_zip(uid, filename, data)
    else:
        raise ValueError("Upload a .csv table, a .txt text file, or a .zip with one folder of images per class.")
    (UPLOAD_DIR / f"{uid}.json").write_text(json.dumps(meta))
    return {**meta, "id": f"{meta['kind']}:{uid}"}


def delete_upload(did: str) -> None:
    uid = did.split(":", 1)[-1]
    for p in UPLOAD_DIR.glob(f"{uid}*"):
        shutil.rmtree(p) if p.is_dir() else p.unlink()


def _read_csv(path: Path):
    import pandas as pd

    sep = "\t" if path.suffix == ".tsv" else None
    return pd.read_csv(path, sep=sep, engine="python")


def _column_info(df) -> list[dict]:
    import pandas as pd

    cols = []
    for c in df.columns:
        s = df[c]
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        cols.append({"name": str(c), "numeric": bool(numeric), "unique": int(s.nunique()),
                     "missing": int(s.isna().sum()), "sample": [str(v) for v in s.dropna().head(3).tolist()]})
    return cols


def _guess_task(df, target: str) -> str:
    import pandas as pd

    s = df[target].dropna()
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return "classification"
    if pd.api.types.is_integer_dtype(s) and s.nunique() <= 20:
        return "classification"
    if s.nunique() <= 10:
        return "classification"
    return "regression"


def _ingest_csv(uid: str, filename: str, data: bytes) -> dict:
    ext = ".tsv" if filename.lower().endswith(".tsv") else ".csv"
    path = UPLOAD_DIR / f"{uid}{ext}"
    path.write_bytes(data)
    try:
        df = _read_csv(path)
    except Exception as e:
        path.unlink(missing_ok=True)
        raise ValueError(f"Couldn't read that CSV: {e}")
    if len(df.columns) < 2 or len(df) < 10:
        path.unlink(missing_ok=True)
        raise ValueError("The table needs at least 2 columns and 10 rows.")
    target = str(df.columns[-1])
    return {"id": uid, "kind": "csv", "filename": filename, "file": path.name, "rows": len(df),
            "columns": _column_info(df), "default_target": target, "default_task": _guess_task(df, target),
            "size": f"{len(df):,} rows × {len(df.columns)} columns",
            "summary": f"Table with {len(df):,} rows. Pick the column to predict.",
            "preview": df.head(8).astype(str).values.tolist(), "header": [str(c) for c in df.columns]}


def _csv_frame(cfg: dict):
    u = _upload_meta(cfg["id"].split(":", 1)[1])
    df = _read_csv(UPLOAD_DIR / u["file"])
    target = cfg.get("target") or u["default_target"]
    if target not in df.columns:
        raise ValueError(f"Column '{target}' is not in the table.")
    task = cfg.get("task") or _guess_task(df, target)
    exclude = set(cfg.get("exclude") or [])
    df = df.dropna(subset=[target])
    return u, df, target, task, exclude


def _encode_table(df, target, exclude):
    import pandas as pd

    numeric, categorical, dropped = {}, {}, []
    for c in df.columns:
        if c == target or c in exclude:
            continue
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            numeric[str(c)] = None
        elif s.nunique() <= 50:
            categorical[str(c)] = sorted(s.dropna().astype(str).unique().tolist())
        else:
            dropped.append(str(c))
    return numeric, categorical, dropped


def _describe_csv(cfg: dict) -> dict:
    u, df, target, task, exclude = _csv_frame(cfg)
    numeric, categorical, dropped = _encode_table(df, target, exclude)
    n_feat = len(numeric) + sum(len(v) for v in categorical.values())
    if task == "classification":
        classes = sorted(df[target].astype(str).unique().tolist())
        out = [len(classes)]
    else:
        classes, out = None, [1]
    return {"id": cfg["id"], "name": u["filename"], "kind": "tabular", "task": task, "input_shape": [max(n_feat, 1)],
            "input_dtype": "float", "output_shape": out, "class_names": classes, "target": target,
            "features": list(numeric) + list(categorical), "dropped": dropped}


def _load_csv(cfg, val_split, fraction, rng) -> Prepared:
    u, df, target, task, exclude = _csv_frame(cfg)
    numeric, categorical, dropped = _encode_table(df, target, exclude)
    if not numeric and not categorical:
        raise ValueError("No usable feature columns — every column was excluded or is free text.")
    tr, va = _split(len(df), val_split, rng)
    tr = _subsample(tr, fraction)
    train_df = df.iloc[tr]
    for c in numeric:
        col = train_df[c].astype(float)
        mean = float(col.mean()) if col.notna().any() else 0.0
        std = float(col.std()) if col.notna().sum() > 1 else 1.0
        numeric[c] = [mean, std if std and std == std and std > 1e-9 else 1.0]
    info = _describe_csv(cfg)
    spec = {"kind": "tabular", "task": task, "numeric": numeric, "categorical": categorical,
            "class_names": info["class_names"], "target": target}
    from .preprocess import prepare

    x, _ = prepare(df.drop(columns=[target]).to_dict("records"), spec)
    if task == "classification":
        lookup = {c: i for i, c in enumerate(info["class_names"])}
        y = torch.tensor([lookup[str(v)] for v in df[target].tolist()], dtype=torch.long)
    else:
        yv = df[target].astype(float).to_numpy(dtype=np.float32)[:, None]
        ym, ys = float(yv[tr].mean()), float(yv[tr].std() + 1e-6)
        spec["target_mean"], spec["target_std"] = [ym], [ys]
        y = torch.tensor((yv - ym) / ys, dtype=torch.float32)
    return Prepared(info, x[tr], y[tr], x[va], y[va], spec, lambda b: b)


IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def _ingest_zip(uid: str, filename: str, data: bytes) -> dict:
    root = UPLOAD_DIR / uid
    root.mkdir(parents=True)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for m in z.infolist():
                p = Path(m.filename)
                if m.is_dir() or p.is_absolute() or ".." in p.parts or p.name.startswith(".") or "__MACOSX" in p.parts:
                    continue
                if p.suffix.lower() not in IMG_EXT:
                    continue
                dest = root / p
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(m) as src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out)
    except zipfile.BadZipFile:
        shutil.rmtree(root, ignore_errors=True)
        raise ValueError("That file isn't a valid zip.")
    base = root
    while True:  # descend through single wrapper folders
        subs = [d for d in base.iterdir() if d.is_dir()]
        files = [f for f in base.iterdir() if f.is_file()]
        if len(subs) == 1 and not files:
            base = subs[0]
        else:
            break
    classes = sorted(d.name for d in base.iterdir() if d.is_dir() and any(f.suffix.lower() in IMG_EXT for f in d.rglob("*")))
    if len(classes) < 2:
        shutil.rmtree(root, ignore_errors=True)
        raise ValueError("The zip needs at least two folders of images — one folder per class (e.g. cats/, dogs/).")
    counts = {c: sum(1 for f in (base / c).rglob("*") if f.suffix.lower() in IMG_EXT) for c in classes}
    total = sum(counts.values())
    return {"id": uid, "kind": "images", "filename": filename, "base": str(base.relative_to(UPLOAD_DIR)),
            "classes": classes, "counts": counts, "size": f"{total:,} images, {len(classes)} classes",
            "summary": ", ".join(f"{c} ({n})" for c, n in counts.items())}


def _load_image_folder(cfg, val_split, fraction, rng, log) -> Prepared:
    u = _upload_meta(cfg["id"].split(":", 1)[1])
    prepare = cfg.get("prepare")
    size = int((prepare or {}).get("size") or cfg.get("image_size") or 64)
    cache = UPLOAD_DIR / f"{u['id']}_{size}.npz"
    spec_base = {"kind": "image", "task": "classification", "channels": 3, "size": [size, size], "background": "white"}
    if cache.exists():
        z = np.load(cache)
        x, y = z["x"], z["y"]
    else:
        from PIL import Image

        log(f"Resizing images to {size}×{size}…")
        base = UPLOAD_DIR / u["base"]
        xs, ys = [], []
        for ci, c in enumerate(u["classes"]):
            for f in sorted((base / c).rglob("*")):
                if f.suffix.lower() not in IMG_EXT:
                    continue
                try:
                    with Image.open(f) as img:
                        xs.append(image_to_array(img, spec_base))
                    ys.append(ci)
                except Exception:
                    continue
        x, y = np.stack(xs), np.array(ys, dtype=np.int64)
        np.savez(cache, x=x, y=y)
    tr, va = _split(len(x), val_split, rng)
    tr = _subsample(tr, fraction)
    xf = x[tr].astype(np.float32) / 255.0
    mean = xf.mean(axis=(0, 2, 3)).tolist()
    std = (xf.std(axis=(0, 2, 3)) + 1e-6).tolist()
    info = describe(cfg)
    if prepare:
        mean, std = list(prepare["mean"]), list(prepare["std"])
    spec = {**spec_base, "mean": mean, "std": std, "class_names": u["classes"]}
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    return Prepared(info, xt[tr], yt[tr], xt[va], yt[va], spec, lambda b: normalize_images(b, spec))


# ---------------------------------------------------------------- text (language models)
_text_cache: dict[str, tuple[float, str, list[str]]] = {}


def _is_text(did: str | None) -> bool:
    return bool(did) and (did.startswith("text:") or BUILTIN.get(did, {}).get("kind") == "text")


def _text_path(did: str) -> Path:
    if did.startswith("text:"):
        return UPLOAD_DIR / _upload_meta(did.split(":", 1)[1])["file"]
    path = DATASET_DIR / f"{did}.txt"
    if not path.exists():  # built on this machine the first time it's used (no download)
        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(T.make_stories() if did == "stories" else T.gather_python(), encoding="utf-8")
    return path


def _text(did: str) -> tuple[str, list[str]]:
    path = _text_path(did)
    mtime = path.stat().st_mtime
    hit = _text_cache.get(str(path))
    if hit and hit[0] == mtime:
        return hit[1], hit[2]
    text = path.read_text(encoding="utf-8")[:MAX_TEXT_CHARS]
    vocab = T.build_vocab(text)
    _text_cache[str(path)] = (mtime, text, vocab)
    return text, vocab


def _context(cfg: dict) -> int:
    return max(8, min(1024, int(cfg.get("context") or DEFAULT_CONTEXT)))


def _describe_text(cfg: dict) -> dict:
    did = cfg["id"]
    text, vocab = _text(did)
    ctx = _context(cfg)
    name = BUILTIN[did]["name"] if did in BUILTIN else _upload_meta(did.split(":", 1)[1])["filename"]
    size = token_vocab_size(cfg["tokenizer"]) if cfg.get("tokenizer") else len(vocab)
    return {"id": did, "name": name, "kind": "text", "task": "next_token", "input_shape": [ctx], "input_dtype": "long",
            "output_shape": [ctx, size], "class_names": None, "vocab_size": size, "context": ctx,
            "characters": len(text), "tokenizer": _tokenizer_name(cfg)}


# ---------------------------------------------------------------- word pieces (tokenizers of downloaded models)
_vocab_cache: dict[str, list[str]] = {}
_ids_cache: dict[tuple, tuple[float, np.ndarray]] = {}
COMMON_TOKENS = 300  # the embedding map shows this many of the most used tokens


def _tokenizer(key: str):
    tok = preprocess.get_tokenizer({"tokenizer": key})
    if tok is None:
        raise ValueError("That model's tokenizer is missing. Open the model again from Projects.")
    return tok


def token_vocab_size(key: str) -> int:
    return _tokenizer(key).get_vocab_size()


def token_vocab(key: str) -> list[str]:
    """Every token as a person would read it: " the", "ing", "##ing", "[CLS]"…"""
    if key not in _vocab_cache:
        tok = _tokenizer(key)
        wordpiece = type(tok.model).__name__ == "WordPiece"
        _vocab_cache[key] = [(tok.id_to_token(i) or "") if wordpiece else tok.decode([i]) for i in range(tok.get_vocab_size())]
    return _vocab_cache[key]


def _tokenizer_name(cfg: dict) -> str | None:
    key = cfg.get("tokenizer")
    if not key:
        return None
    from . import hub

    m = hub.meta(key)
    return m["name"] if m else key


def _common(ids: np.ndarray, size: int) -> list[int]:
    counts = np.bincount(ids.reshape(-1), minlength=size)
    return [int(i) for i in np.argsort(-counts)[:COMMON_TOKENS] if counts[i] > 0]


def _load_text(cfg, val_split, fraction, rng, log) -> Prepared:
    """Cut the text into windows of `context` characters. The target for each window is the same
    window shifted by one character: at every position the model learns to predict what comes next."""
    did = cfg["id"]
    text, vocab = _text(did)
    ctx = _context(cfg)
    key = cfg.get("tokenizer")
    if key:  # a downloaded model reads word pieces with its own tokenizer
        path = _text_path(did)
        hit = _ids_cache.get((str(path), key))
        if hit and hit[0] == path.stat().st_mtime:
            ids = hit[1]
        else:
            log("Splitting the text into word pieces…")
            ids = np.asarray(_tokenizer(key).encode(text).ids, dtype=np.int64)
            _ids_cache[(str(path), key)] = (path.stat().st_mtime, ids)
        vocab = token_vocab(key)
    else:
        stoi = {c: i for i, c in enumerate(vocab)}
        unknown = stoi.get(T.UNKNOWN, 0)
        ids = np.fromiter((stoi.get(c, unknown) for c in text), dtype=np.int64, count=len(text))
    n_val = max(ctx + 1, int(len(ids) * val_split))
    if len(ids) - n_val < (ctx + 1) * 8:
        raise ValueError(f"The text is too short for a context of {ctx} characters. Use a longer text or a shorter context.")
    # validation = the end of the text, so it's never seen during training
    win_tr = np.lib.stride_tricks.sliding_window_view(ids[:-n_val], ctx + 1)[:: max(1, ctx // 2)]
    win_va = np.lib.stride_tricks.sliding_window_view(ids[-n_val:], ctx + 1)[::ctx][:2000]
    pick = _subsample(rng.permutation(len(win_tr)), fraction)[:MAX_TRAIN_WINDOWS]
    win_tr = win_tr[np.sort(pick)]
    info = _describe_text(cfg)
    prompt = BUILTIN[did]["prompt"] if did in BUILTIN else T.default_prompt(text)
    spec = {"kind": "text", "task": "next_token", "vocab": vocab, "context": ctx,
            "unknown": None if key else stoi.get(T.UNKNOWN), "prompt": prompt, "class_names": None}
    if key:
        spec.update(tokenizer=key, common=_common(ids, len(vocab)))

    def xy(w):
        return torch.from_numpy(w[:, :-1].copy()), torch.from_numpy(w[:, 1:].copy())

    xtr, ytr = xy(win_tr)
    xva, yva = xy(win_va)
    if key:
        log(f"{len(text):,} characters = {len(ids):,} word pieces ({_tokenizer_name(cfg)} knows {len(vocab):,}) · "
            f"windows of {ctx} word pieces")
    else:
        log(f"{len(text):,} characters, {len(vocab)} different ones · windows of {ctx} characters")
    return Prepared(info, xtr, ytr, xva, yva, spec, lambda b: b)


# ---------------------------------------------------------------- sentences (sorting text into classes)
def _sentence_chars(texts) -> list[str]:
    return ["<pad>"] + sorted(set("".join(texts)))


def _describe_sentences(cfg: dict) -> dict:
    did = cfg["id"]
    b = BUILTIN[did]
    ctx = _context(cfg)
    size = token_vocab_size(cfg["tokenizer"]) if cfg.get("tokenizer") else len(_sentence_chars(t for t, _ in T.make_reviews()))
    return {"id": did, "name": b["name"], "kind": "sentences", "task": "classification", "input_shape": [ctx],
            "input_dtype": "long", "output_shape": [len(b["class_names"])], "class_names": b["class_names"],
            "vocab_size": size, "context": ctx, "tokenizer": _tokenizer_name(cfg)}


def _load_sentences(cfg, val_split, fraction, rng, log) -> Prepared:
    """Each sentence becomes a fixed-length row of token ids (padded at the end), with its class."""
    did, b = cfg["id"], BUILTIN[cfg["id"]]
    pairs = T.make_reviews()
    texts = [t for t, _ in pairs]
    ctx = _context(cfg)
    key = cfg.get("tokenizer")
    spec = {"kind": "sentences", "task": "classification", "context": ctx, "class_names": b["class_names"],
            "prompt": b["prompt"], "unknown": None}
    if key:
        tok = _tokenizer(key)
        pad = tok.token_to_id("[PAD]")
        spec.update(tokenizer=key, special=True, vocab=token_vocab(key), pad=pad if pad is not None else 0)
    else:  # one token per character, 0 = padding
        spec.update(tokenizer=None, special=False, vocab=_sentence_chars(texts), pad=0)
    x = torch.tensor([preprocess.pad_ids(preprocess.encode(t, spec), spec) for t in texts], dtype=torch.long)
    y = torch.tensor([lab for _, lab in pairs], dtype=torch.long)
    tr, va = _split(len(x), val_split, rng)
    tr = _subsample(tr, fraction)
    spec["common"] = _common(x[tr].numpy(), len(spec["vocab"]))
    log(f"{len(texts):,} sentences · up to {ctx} {'word pieces' if key else 'characters'} each")
    return Prepared(_describe_sentences(cfg), x[tr], y[tr], x[va], y[va], spec, lambda b: b)


def _ingest_text(uid: str, filename: str, data: bytes) -> dict:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    text = T.clean(text)
    if len(text.strip()) < 2000:
        raise ValueError("That text is too short to learn from. Use at least a few pages (2,000+ characters).")
    path = UPLOAD_DIR / f"{uid}.txt"
    path.write_text(text, encoding="utf-8")
    vocab = T.build_vocab(text)
    start = " ".join(text.split())[:90]
    return {"id": uid, "kind": "text", "filename": filename, "file": path.name, "characters": len(text),
            "size": f"{len(text):,} characters", "summary": f"{len(vocab)} different characters. Starts: “{start}…”"}
