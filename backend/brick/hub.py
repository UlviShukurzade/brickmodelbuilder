"""Open models downloaded from Hugging Face as bricks you can look into and edit.

Only what is needed is downloaded: the model's config, its weights as .safetensors (a format
that holds numbers only, never code) and, for text models, its tokenizer. The model is then
laid out as bricks, and its learned numbers are copied into those bricks and saved in
data/models/<key>/weights.safetensors as "<brick id>/<name>".

A brick keeps those numbers for as long as it keeps its id and its size. Change a brick's size
and only that brick starts fresh, from random numbers, while every other brick keeps what it
learned: that is fine-tuning.

Supported families: ResNet and MobileNetV2 (sort photos; Hugging Face and timm layouts), ViT and
DeiT (transformers that read photos as patches), GPT-2 and GPT-Neo (write text), BERT and
DistilBERT (read sentences). Any Hugging Face model of those families can be opened, within a size
limit. When a model only offers the older .bin weights, Brick uses the .safetensors copy that
Hugging Face's own converter bot offers on the model's page, if there is one.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from pathlib import Path

import torch

from .store import DATA_DIR

MODELS_DIR = DATA_DIR / "models"
HF = "https://huggingface.co"
CONVERTER = 1               # bump when the bricks a model is turned into change: models are then converted again
MAX_BYTES = 1_200_000_000   # bigger weights don't leave room on a laptop for the live pictures and training
UA = {"User-Agent": "brick-model-builder"}

# "small": quick on most laptops. "big": needs more memory and patience.
FEATURED = [
    {"repo": "edadaltocg/resnet18_cifar10", "name": "ResNet-18 (CIFAR-10)", "subtitle": "Sorts small photos",
     "description": "Already trained on CIFAR-10, the photo set built into Brick, and right about 95% of the time. "
                    "Look inside a model that works, without waiting for it to learn.", "size": "45 MB",
     "family": "timm_resnet", "group": "small", "labels": "cifar10"},
    {"repo": "timm/mobilenetv2_100.ra_in1k", "name": "MobileNetV2", "subtitle": "Sorts photos · made for phones",
     "description": "Tells 1,000 kinds of things apart with 3.5 million numbers. It filters each map on its own "
                    "first, which costs far less than mixing them all at once.", "size": "14 MB",
     "family": "timm_mobilenetv2", "group": "small", "labels": "imagenet"},
    {"repo": "facebook/deit-tiny-patch16-224", "name": "DeiT-tiny", "subtitle": "A transformer for photos · from Meta",
     "description": "Cuts each photo into 196 small squares and reads them like words. See which squares it pays "
                    "attention to.", "size": "23 MB", "family": "vit", "group": "small"},
    {"repo": "roneneldan/TinyStories-8M", "name": "TinyStories-8M", "subtitle": "Writes stories",
     "description": "A small model that learned only from simple children's stories, and writes them surprisingly "
                    "well for its size.", "size": "112 MB", "family": "gpt_neo", "group": "small"},
    {"repo": "roneneldan/TinyStories-1M", "name": "TinyStories-1M", "subtitle": "Writes stories · the tiniest",
     "description": "The same idea with an eighth of the numbers. Compare it with the 8M one to see what size buys.",
     "size": "49 MB", "family": "gpt_neo", "group": "small"},
    {"repo": "philschmid/tiny-bert-sst2-distilled", "name": "Tiny BERT (sentiment)", "subtitle": "Reads sentences",
     "description": "Tells positive reviews from negative ones with 4 million numbers, about 15 times fewer than "
                    "DistilBERT.", "size": "18 MB", "family": "bert", "group": "small"},
    {"repo": "microsoft/resnet-18", "name": "ResNet-18", "subtitle": "Sorts photos · from Microsoft",
     "description": "Learned from 1.2 million photos to tell 1,000 kinds of things apart. See what its filters "
                    "picked up, then teach it your own classes.", "size": "47 MB", "family": "resnet", "group": "big"},
    {"repo": "openai-community/gpt2", "name": "GPT-2 small", "subtitle": "Writes text · from OpenAI",
     "description": "OpenAI's 2019 language model, trained on 8 million web pages. Watch it guess the next word, "
                    "then train it further on your own text.", "size": "548 MB", "family": "gpt2", "group": "big"},
    {"repo": "distilbert/distilbert-base-uncased-finetuned-sst-2-english", "name": "DistilBERT (sentiment)",
     "subtitle": "Reads sentences · from Hugging Face",
     "description": "Trained to tell positive movie reviews from negative ones. See which words push it "
                    "toward its answer.", "size": "268 MB", "family": "distilbert", "group": "big"},
]

FAMILIES = {"resnet": "ResNet", "timm_resnet": "ResNet", "timm_mobilenetv2": "MobileNetV2", "vit": "ViT",
            "gpt2": "GPT-2", "gpt_neo": "GPT-Neo", "distilbert": "DistilBERT", "bert": "BERT"}
TEXT_FAMILIES = ("gpt2", "gpt_neo", "distilbert", "bert")
CIFAR10 = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


class Unsupported(ValueError):
    """The model can't be opened (unknown family, too big, no .safetensors…)."""


def key_for(repo: str) -> str:
    return repo.lower().replace("/", "--")


def _dir(key: str) -> Path:
    return MODELS_DIR / key


# ---------------------------------------------------------------- status & catalog
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


def meta(key: str) -> dict | None:
    """The converted model's description (graph, labels, how its input is prepared), or None."""
    p = _dir(key) / "model.json"
    try:
        m = json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return m if m.get("converter") == CONVERTER and (_dir(key) / "weights.safetensors").exists() else None


def status(repo: str) -> dict:
    key = key_for(repo)
    if meta(key):
        return {"state": "ready"}
    with _jobs_lock:
        job = dict(_jobs.get(key) or {})
    return job or {"state": "none"}


def list_models() -> list[dict]:
    """The featured models, then any other model opened before."""
    out = [{**f, "key": key_for(f["repo"]), **status(f["repo"])} for f in FEATURED]
    seen = {m["key"] for m in out}
    if MODELS_DIR.exists():
        for p in sorted(MODELS_DIR.glob("*/model.json")):
            m = meta(p.parent.name)
            if m and m["key"] not in seen:
                out.append({"repo": m["repo"], "key": m["key"], "name": m["name"], "family": m["family"], "group": "other",
                            "subtitle": f"{FAMILIES[m['family']]} · opened before",
                            "description": m.get("description", ""), "size": _mb(m.get("bytes", 0)), "state": "ready"})
                seen.add(m["key"])
    with _jobs_lock:
        jobs = {k: dict(v) for k, v in _jobs.items()}
    for key, job in jobs.items():  # other models someone asked for: downloading, or why they couldn't be opened
        if key not in seen and job.get("repo"):
            out.append({"repo": job["repo"], "key": key, "name": job["repo"].split("/")[-1], "family": "", "group": "other",
                        "subtitle": "From Hugging Face", "description": "", "size": _mb(job.get("total", 0)), **job})
    return out


def _mb(n: int) -> str:
    return f"{n / 1e6:,.0f} MB" if n else ""


# ---------------------------------------------------------------- downloading
def start(repo: str) -> dict:
    """Download and convert a model in the background. Poll status() to follow it."""
    repo = (repo or "").strip().strip("/")
    m = re.match(r"^https?://huggingface\.co/([^/]+/[^/?#]+)", repo)
    if m:
        repo = m.group(1)
    if not REPO_RE.match(repo):
        raise Unsupported("Give a Hugging Face model name like openai-community/gpt2.")
    key = key_for(repo)
    if meta(key):
        return {"repo": repo, "key": key, "state": "ready"}
    with _jobs_lock:
        job = _jobs.get(key)
        if job and job["state"] in ("checking", "downloading", "converting"):
            return {"repo": repo, "key": key, **job}
        _jobs[key] = {"state": "checking", "done": 0, "total": 0, "repo": repo}
    threading.Thread(target=_job, args=(repo, key), daemon=True, name=f"hub-{key}").start()
    return {"repo": repo, "key": key, **_jobs[key]}


def _set(key: str, **kw) -> None:
    with _jobs_lock:
        _jobs.setdefault(key, {}).update(kw)


def _job(repo: str, key: str) -> None:
    tmp = _dir(key) / "download"
    try:
        tmp.mkdir(parents=True, exist_ok=True)
        config = json.loads(_get(f"{HF}/{repo}/resolve/main/config.json", missing=f"{repo} isn't on Hugging Face "
                                 "(or it's private)."))
        family = _family(config)
        files = _files(repo)
        rev, source = "main", None
        if "model.safetensors" not in files:
            if "model.safetensors.index.json" in files:
                raise Unsupported("This model's weights are split into several files, which Brick can't open yet.")
            bot = _bot_copy(repo)
            if not bot:
                raise Unsupported("This model has no .safetensors weights. Brick only opens .safetensors, because the "
                                  "older .bin format can run code when it's loaded.")
            rev, files["model.safetensors"] = bot[0], bot[1]
            source = f"the .safetensors copy Hugging Face's converter made ({bot[0].replace('refs/pr/', 'pull request #')})"
        size = files["model.safetensors"]
        if size > MAX_BYTES:
            raise Unsupported(f"This model is {size / 1e9:.1f} GB. Brick opens models up to {MAX_BYTES / 1e9:.1f} GB, "
                              "so there's room left to look inside it and train it on a laptop.")
        _set(key, state="downloading", total=size, done=0)
        weights = tmp / "model.safetensors"
        _download(f"{HF}/{repo}/resolve/{rev.replace('/', '%2F')}/model.safetensors", weights, key)
        extra = {"source": source, "labels": _featured_labels(repo)}
        if family in TEXT_FAMILIES:
            extra["tokenizer"] = _fetch_tokenizer(repo, files, tmp, family)
        for name in ("preprocessor_config.json", "tokenizer_config.json"):
            if name in files:
                extra[name] = json.loads(_get(f"{HF}/{repo}/resolve/main/{name}"))
        _set(key, state="converting")
        _convert(repo, key, family, config, weights, extra, size)
        _set(key, state="ready")
    except Exception as e:  # shown to the person who asked for the model
        msg = str(e) if isinstance(e, (Unsupported, urllib.error.URLError)) else f"{type(e).__name__}: {e}"
        _set(key, state="error", error=msg)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _get(url: str, missing: str | None = None) -> bytes:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404) and missing:
            raise Unsupported(missing) from None
        raise


def _files(repo: str) -> dict[str, int]:
    info = json.loads(_get(f"{HF}/api/models/{repo}?blobs=true"))
    return {s["rfilename"]: int(s.get("size") or 0) for s in info.get("siblings", [])}


def _bot_copy(repo: str) -> tuple[str, int] | None:
    """Many models from before .safetensors only offer .bin weights. Hugging Face's converter bot then
    opens a pull request on the model's page with a .safetensors copy: the newest one, if any."""
    from urllib.parse import quote

    prs = json.loads(_get(f"{HF}/api/models/{repo}/discussions?type=pull_request")).get("discussions", [])
    for pr in sorted(prs, key=lambda d: -int(d.get("num", 0))):
        if (pr.get("author") or {}).get("name") != "SFconvertbot" or pr.get("status") != "open":
            continue
        rev = f"refs/pr/{pr['num']}"
        tree = json.loads(_get(f"{HF}/api/models/{repo}/tree/{quote(rev, safe='')}"))
        size = next((int(t.get("size") or 0) for t in tree if t.get("path") == "model.safetensors"), 0)
        if size:
            return rev, size
    return None


def _featured_labels(repo: str):
    f = next((f for f in FEATURED if f["repo"] == repo), None)
    return (f or {}).get("labels")


def _imagenet_labels() -> list[str]:
    """ImageNet's 1,000 class names, for models whose config doesn't list them (timm's)."""
    path = MODELS_DIR / "imagenet-labels.json"
    if path.exists():
        return json.loads(path.read_text())
    cfg = json.loads(_get(f"{HF}/microsoft/resnet-18/resolve/main/config.json"))
    labels = _labels(cfg)
    path.write_text(json.dumps(labels))
    return labels


def _download(url: str, dest: Path, key: str) -> None:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        if total:
            _set(key, total=total)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            _set(key, done=done)


def _family(config: dict) -> str:
    t = config.get("model_type")
    if t in ("resnet", "gpt2", "gpt_neo", "distilbert", "bert", "vit"):
        return t
    arch = str(config.get("architecture") or "")  # models made with timm describe themselves this way
    if not t and re.match(r"^resnet\d+$", arch):
        return "timm_resnet"
    if not t and arch.startswith("mobilenetv2_"):
        return "timm_mobilenetv2"
    raise Unsupported(f"Brick can open ResNet, MobileNetV2, ViT, GPT-2, GPT-Neo, BERT and DistilBERT models so far. "
                      f"This one is '{t or arch or 'unknown'}', which isn't one of them yet.")


def _fetch_tokenizer(repo: str, files: dict, tmp: Path, family: str) -> str:
    """The tokenizer as one tokenizer.json, built from the older vocab files if the model has none."""
    from tokenizers import Tokenizer

    for name in ("tokenizer.json", "onnx/tokenizer.json"):
        if name in files:
            path = tmp / "tokenizer.json"
            path.write_bytes(_get(f"{HF}/{repo}/resolve/main/{name}"))
            Tokenizer.from_file(str(path))  # make sure it reads
            return str(path)
    if family in ("gpt2", "gpt_neo") and "vocab.json" in files and "merges.txt" in files:
        from tokenizers import ByteLevelBPETokenizer

        (tmp / "vocab.json").write_bytes(_get(f"{HF}/{repo}/resolve/main/vocab.json"))
        (tmp / "merges.txt").write_bytes(_get(f"{HF}/{repo}/resolve/main/merges.txt"))
        tok = ByteLevelBPETokenizer(str(tmp / "vocab.json"), str(tmp / "merges.txt"))
    elif family in ("distilbert", "bert") and "vocab.txt" in files:
        from tokenizers import BertWordPieceTokenizer

        (tmp / "vocab.txt").write_bytes(_get(f"{HF}/{repo}/resolve/main/vocab.txt"))
        cfg = json.loads(_get(f"{HF}/{repo}/resolve/main/tokenizer_config.json")) if "tokenizer_config.json" in files else {}
        tok = BertWordPieceTokenizer(str(tmp / "vocab.txt"), lowercase=bool(cfg.get("do_lower_case", True)))
    else:
        raise Unsupported("This model doesn't come with a tokenizer Brick can read.")
    path = tmp / "tokenizer.json"
    tok.save(str(path))
    return str(path)


# ---------------------------------------------------------------- converting: model -> bricks
STEP_Y = 96


class _Builder:
    """Collects bricks, wires and each brick's learned numbers."""

    def __init__(self, key: str):
        self.key = key
        self.nodes: list[dict] = []
        self.edges: list[dict] = []
        self.tensors: dict[str, torch.Tensor] = {}

    def add(self, nid: str, type_: str, params: dict, x: float, y: float, src=None, weights: dict | None = None) -> str:
        node = {"id": nid, "type": type_, "params": params, "position": {"x": x, "y": y}}
        if weights:
            node["pretrained"] = self.key
            for name, t in weights.items():
                self.tensors[f"{nid}/{name}"] = t.detach().to(torch.float32 if t.is_floating_point() else t.dtype).contiguous().clone()
        self.nodes.append(node)
        for s in ([src] if isinstance(src, str) else src or []):
            self.edges.append({"id": f"e-{s}-{nid}", "source": s, "target": nid})
        return nid

    def graph(self) -> dict:
        return {"nodes": self.nodes, "edges": self.edges}


class _Weights:
    """Reads tensors from a downloaded .safetensors file, by name, with or without the model's prefix."""

    def __init__(self, path: Path, prefixes: tuple[str, ...]):
        from safetensors import safe_open

        self.f = safe_open(str(path), framework="pt")
        self.names = set(self.f.keys())
        self.prefixes = prefixes

    def has(self, name: str) -> bool:
        return any(p + name in self.names for p in self.prefixes)

    def __call__(self, name: str) -> torch.Tensor:
        for p in self.prefixes:
            if p + name in self.names:
                return self.f.get_tensor(p + name)
        raise KeyError(f"The weights have no '{name}'.")


def _bn(w: _Weights, prefix: str) -> dict:
    out = {k: w(f"{prefix}.{k}") for k in ("weight", "bias", "running_mean", "running_var")}
    out["num_batches_tracked"] = w(f"{prefix}.num_batches_tracked") if w.has(f"{prefix}.num_batches_tracked") else torch.tensor(0)
    return out


IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
COL, MAIN, SHORT = 860, 140, -280  # conv nets: one column per stage; a block's main path right of its skip connection


def _conv(c: int, k: int, s: int, groups: int = 1) -> dict:
    p = {"out_channels": c, "kernel_size": k, "stride": s, "padding": "same", "bias": False}
    if groups != 1:
        p["groups"] = groups
    return p


def _block(b: _Builder, tag: str, inp: str, x0: float, y: float, plan: list, skip, end_act: str | None):
    """One block laid out down the page: Conv → Batch Norm (→ activation) for each step of `plan`
    [(conv params, conv weights, batch norm weights, activation brick or None)], then the skip
    connection: None (no skip), "same" (the block's input as it is) or (conv params, conv weights,
    batch norm weights) when the input has to be resized to fit. Returns (last brick, y below it)."""
    if isinstance(skip, tuple):
        b.add(f"{tag}-skip-conv", "Conv2d", skip[0], x0 + SHORT, y, inp, skip[1])
        skip_id = b.add(f"{tag}-skip-bn", "BatchNorm", {}, x0 + SHORT, y + STEP_Y, f"{tag}-skip-conv", skip[2])
    else:
        skip_id = inp if skip == "same" else None
    x = x0 + MAIN if skip_id else x0
    src = inp
    for ci, (params, cw, bw, act) in enumerate(plan):
        cid = b.add(f"{tag}-conv{ci + 1}", "Conv2d", params, x, y, src, cw)
        y += STEP_Y
        src = b.add(f"{tag}-bn{ci + 1}", "BatchNorm", {}, x, y, cid, bw)
        y += STEP_Y
        if act:
            src = b.add(f"{tag}-{'relu' if act == 'ReLU' else 'act'}{ci + 1}", act, {}, x, y, src)
            y += STEP_Y
    if skip_id:
        src = b.add(f"{tag}-add", "Add", {}, x0, y, [skip_id, src])
        y += STEP_Y
    if end_act:
        src = b.add(f"{tag}-{'relu' if end_act == 'ReLU' else 'act'}", end_act, {}, x0, y, src)
        y += STEP_Y
    return src, y


def _head_labels(config: dict, extra: dict, n: int) -> list[str] | None:
    labels = _labels(config)
    if not labels and extra.get("labels") == "cifar10":
        labels = CIFAR10
    if not labels and (extra.get("labels") == "imagenet" or n == 1000):
        labels = _imagenet_labels()
    if not labels or len(labels) != n:  # its answers have no names: keep what it learned, and number them
        labels = [f"class {i + 1}" for i in range(n)]
    return labels


def _image_info(b: _Builder, size: int, mean, std, labels, train: dict | None = None) -> dict:
    b.nodes[0]["params"]["shape"] = [3, size, size]
    prepare = {"size": size, "mean": list(mean), "std": list(std)}
    return {"kind": "image", "labels": labels, "prepare": prepare, "dataset": {"id": "cifar10", "prepare": prepare},
            "training": train or {"epochs": 2, "batch_size": 32, "lr": 0.0003, "optimizer": "adamw", "scheduler": "cosine",
                                  "augment": True},
            "head": "classifier"}


def _classifier(b: _Builder, src: str, x0: float, y: float, labels, weight, bias) -> None:
    if labels and weight is not None:
        b.add("classifier", "Linear", {"out_features": len(labels), "bias": True}, x0, y, src, {"weight": weight, "bias": bias})
    else:  # no head to keep: a fresh one, to be fitted to the data
        b.add("classifier", "Linear", {"out_features": 10, "bias": True}, x0, y, src)
    b.add("output", "Output", {}, x0, y + STEP_Y, "classifier")


def _resnet(b: _Builder, config: dict, w: _Weights, extra: dict) -> dict:
    """ResNet as Hugging Face's transformers lays it out."""
    sizes, depths = config["hidden_sizes"], config["depths"]
    bottleneck = config.get("layer_type") == "bottleneck"
    stride_in_1x1 = bool(config.get("downsample_in_bottleneck"))
    emb = config.get("embedding_size", 64)

    # the stem: a big 7×7 filter, then max pool, each shrinking the picture by half
    pre = "embedder.embedder"
    y = 0
    b.add("input", "Input", {"shape": [3, 224, 224], "dtype": "float"}, 0, y)
    y += STEP_Y
    b.add("stem-conv", "Conv2d", _conv(emb, 7, 2), 0, y, "input", {"weight": w(f"{pre}.convolution.weight")})
    y += STEP_Y
    b.add("stem-bn", "BatchNorm", {}, 0, y, "stem-conv", _bn(w, f"{pre}.normalization"))
    y += STEP_Y
    b.add("stem-relu", "ReLU", {}, 0, y, "stem-bn")
    y += STEP_Y
    last = b.add("stem-pool", "MaxPool2d", {"kernel_size": 3, "stride": 2, "padding": 1}, 0, y, "stem-relu")
    top = y + STEP_Y

    cin = emb
    for si, (cout, depth) in enumerate(zip(sizes, depths)):
        x0, y = si * COL, top
        for li in range(depth):
            stride = (2 if config.get("downsample_in_first_stage") else 1) if si == 0 and li == 0 else 2 if li == 0 else 1
            p = f"encoder.stages.{si}.layers.{li}"
            skip = ((_conv(cout, 1, stride), {"weight": w(f"{p}.shortcut.convolution.weight")}, _bn(w, f"{p}.shortcut.normalization"))
                    if cin != cout or stride != 1 else "same")
            if bottleneck:
                mid = cout // config.get("reduction", 4)
                steps = [(mid, 1, stride if stride_in_1x1 else 1), (mid, 3, 1 if stride_in_1x1 else stride), (cout, 1, 1)]
            else:
                steps = [(cout, 3, stride), (cout, 3, 1)]
            plan = [(_conv(c, k, s), {"weight": w(f"{p}.layer.{ci}.convolution.weight")}, _bn(w, f"{p}.layer.{ci}.normalization"),
                     "ReLU" if ci < len(steps) - 1 else None) for ci, (c, k, s) in enumerate(steps)]
            last, y = _block(b, f"s{si + 1}b{li + 1}", last, x0, y, plan, skip, "ReLU")
            cin = cout
    b.add("pool", "GlobalAvgPool", {}, x0, y, last)
    labels = _head_labels(config, extra, len(_labels(config) or [])) if w.has("classifier.1.weight") else None
    _classifier(b, "pool", x0, y + STEP_Y, labels, w("classifier.1.weight") if labels else None,
                w("classifier.1.bias") if labels else None)

    pp = extra.get("preprocessor_config.json") or {}
    size = pp.get("size", 224)
    size = size.get("shortest_edge", 224) if isinstance(size, dict) else int(size)
    return _image_info(b, size, pp.get("image_mean") or IMAGENET_MEAN, pp.get("image_std") or IMAGENET_STD, labels)


def _timm_cfg(config: dict) -> tuple[int, list, list]:
    pc = config.get("pretrained_cfg") or {}
    size = (config.get("input_size") or pc.get("input_size") or [3, 224, 224])[-1]
    return int(size), config.get("mean") or pc.get("mean") or IMAGENET_MEAN, config.get("std") or pc.get("std") or IMAGENET_STD


def _timm_resnet(b: _Builder, config: dict, w: _Weights, extra: dict) -> dict:
    """ResNet as timm (and torchvision) lay it out. A 3×3 first filter means a version for small photos
    (CIFAR): no shrinking at the start, so 32×32 pictures keep their detail."""
    size, mean, std = _timm_cfg(config)
    if w.has("layer2.0.downsample.2.weight"):
        raise Unsupported("This ResNet variant (with average pooling in its skip connections) isn't supported yet.")
    stem = w("conv1.weight")
    k, emb = stem.shape[-1], stem.shape[0]
    small = k == 3
    b.add("input", "Input", {"shape": [3, size, size], "dtype": "float"}, 0, 0)
    y = STEP_Y
    b.add("stem-conv", "Conv2d", _conv(emb, k, 1 if small else 2), 0, y, "input", {"weight": stem})
    b.add("stem-bn", "BatchNorm", {}, 0, y := y + STEP_Y, "stem-conv", _bn(w, "bn1"))
    last = b.add("stem-relu", "ReLU", {}, 0, y := y + STEP_Y, "stem-bn")
    if not small:
        last = b.add("stem-pool", "MaxPool2d", {"kernel_size": 3, "stride": 2, "padding": 1}, 0, y := y + STEP_Y, last)
    top = y + STEP_Y
    si = 1
    while w.has(f"layer{si}.0.conv1.weight"):
        x0, y = (si - 1) * COL, top
        li = 0
        while w.has(f"layer{si}.{li}.conv1.weight"):
            p = f"layer{si}.{li}"
            stride = 2 if si > 1 and li == 0 else 1
            convs = [w(f"{p}.conv{j}.weight") for j in (1, 2, 3) if w.has(f"{p}.conv{j}.weight")]
            at = 1 if len(convs) == 3 else 0  # bottleneck blocks shrink in their 3×3 filter, basic ones in the first
            plan = [(_conv(c.shape[0], c.shape[-1], stride if j == at else 1), {"weight": c}, _bn(w, f"{p}.bn{j + 1}"),
                     "ReLU" if j < len(convs) - 1 else None) for j, c in enumerate(convs)]
            ds = f"{p}.downsample"
            skip = ((_conv(convs[-1].shape[0], 1, stride), {"weight": w(f"{ds}.0.weight")}, _bn(w, f"{ds}.1"))
                    if w.has(f"{ds}.0.weight") else "same")
            last, y = _block(b, f"s{si}b{li + 1}", last, x0, y, plan, skip, "ReLU")
            li += 1
        si += 1
    b.add("pool", "GlobalAvgPool", {}, x0, y, last)
    n = w("fc.weight").shape[0]
    labels = _head_labels(config, extra, n)
    _classifier(b, "pool", x0, y + STEP_Y, labels, w("fc.weight"), w("fc.bias"))
    train = {"epochs": 2, "batch_size": 64, "lr": 0.0001, "optimizer": "adamw", "scheduler": "cosine", "augment": True}
    return _image_info(b, size, mean, std, labels, train if small else None)


MOBILENET_STRIDES = [1, 2, 2, 2, 1, 2, 1]  # MobileNetV2's seven stages: the first block of each shrinks by this


def _timm_mobilenetv2(b: _Builder, config: dict, w: _Weights, extra: dict) -> dict:
    """MobileNetV2 as timm lays it out. Each block widens the maps (1×1 filters), filters every map on
    its own (a 3×3 depthwise conv), then narrows them again; a skip connection joins blocks of one size."""
    size, mean, std = _timm_cfg(config)
    stages = 0
    while w.has(f"blocks.{stages}.0.conv_dw.weight"):
        stages += 1
    if stages != len(MOBILENET_STRIDES):
        raise Unsupported("This MobileNet has an unusual number of stages, which Brick doesn't know yet.")
    stem = w("conv_stem.weight")
    b.add("input", "Input", {"shape": [3, size, size], "dtype": "float"}, 0, 0)
    b.add("stem-conv", "Conv2d", _conv(stem.shape[0], stem.shape[-1], 2), 0, STEP_Y, "input", {"weight": stem})
    b.add("stem-bn", "BatchNorm", {}, 0, 2 * STEP_Y, "stem-conv", _bn(w, "bn1"))
    last = b.add("stem-act", "ReLU6", {}, 0, 3 * STEP_Y, "stem-bn")
    top, col = 4 * STEP_Y, 600
    cin = stem.shape[0]
    for si in range(stages):
        x0, y = si * col, top
        li = 0
        while w.has(f"blocks.{si}.{li}.conv_dw.weight"):
            p = f"blocks.{si}.{li}"
            stride = MOBILENET_STRIDES[si] if li == 0 else 1
            dw = w(f"{p}.conv_dw.weight")
            if w.has(f"{p}.conv_pwl.weight"):  # widen, filter each map, narrow
                pw, pwl = w(f"{p}.conv_pw.weight"), w(f"{p}.conv_pwl.weight")
                mid, cout = pw.shape[0], pwl.shape[0]
                plan = [(_conv(mid, 1, 1), {"weight": pw}, _bn(w, f"{p}.bn1"), "ReLU6"),
                        (_conv(mid, dw.shape[-1], stride, groups=mid), {"weight": dw}, _bn(w, f"{p}.bn2"), "ReLU6"),
                        (_conv(cout, 1, 1), {"weight": pwl}, _bn(w, f"{p}.bn3"), None)]
            else:  # the first block: filter each map, then mix them
                pw = w(f"{p}.conv_pw.weight")
                cout = pw.shape[0]
                plan = [(_conv(cin, dw.shape[-1], stride, groups=cin), {"weight": dw}, _bn(w, f"{p}.bn1"), "ReLU6"),
                        (_conv(cout, 1, 1), {"weight": pw}, _bn(w, f"{p}.bn2"), None)]
            last, y = _block(b, f"s{si + 1}b{li + 1}", last, x0, y, plan, "same" if stride == 1 and cin == cout else None, None)
            cin = cout
            li += 1
    head = w("conv_head.weight")
    b.add("head-conv", "Conv2d", _conv(head.shape[0], 1, 1), x0, y, last, {"weight": head})
    b.add("head-bn", "BatchNorm", {}, x0, y := y + STEP_Y, "head-conv", _bn(w, "bn2"))
    b.add("head-act", "ReLU6", {}, x0, y := y + STEP_Y, "head-bn")
    b.add("pool", "GlobalAvgPool", {}, x0, y := y + STEP_Y, "head-act")
    b.add("drop", "Dropout", {"p": 0.2}, x0, y := y + STEP_Y, "pool")
    n = w("classifier.weight").shape[0]
    labels = _head_labels(config, extra, n)
    _classifier(b, "drop", x0, y + STEP_Y, labels, w("classifier.weight"), w("classifier.bias"))
    return _image_info(b, size, mean, std, labels)


def _vit(b: _Builder, config: dict, w: _Weights, extra: dict) -> dict:
    """A vision transformer (ViT, DeiT): the photo is cut into squares, each square becomes one
    position, a class token is put in front, and the answer is read from it at the end."""
    d, heads, n, ff = config["hidden_size"], config["num_attention_heads"], config["num_hidden_layers"], config["intermediate_size"]
    patch, size = config.get("patch_size", 16), config.get("image_size", 224)
    act = config.get("hidden_act", "gelu")
    act = act if act in ("gelu", "relu") else "gelu"
    drop = float(config.get("hidden_dropout_prob", 0.0))
    e = "embeddings"
    pos = w(f"{e}.position_embeddings")
    y = 0
    b.add("input", "Input", {"shape": [3, size, size], "dtype": "float"}, 0, y)
    b.add("patches", "Conv2d", {"out_channels": d, "kernel_size": patch, "stride": patch, "padding": "valid", "bias": True},
          0, y := y + STEP_Y, "input",
          {"weight": w(f"{e}.patch_embeddings.projection.weight"), "bias": w(f"{e}.patch_embeddings.projection.bias")})
    b.add("to-positions", "ToSequence", {}, 0, y := y + STEP_Y, "patches")
    b.add("class-token", "ClassToken", {}, 0, y := y + STEP_Y, "to-positions", {"token": w(f"{e}.cls_token")})
    last = b.add("positions", "PositionalEmbedding", {"max_len": int(pos.shape[1])}, 0, y := y + STEP_Y, "class-token",
                 {"pos": pos})
    for i in range(n):
        p = f"encoder.layer.{i}"
        lin = lambda name: (w(f"{p}.{name}.weight"), w(f"{p}.{name}.bias"))  # noqa: E731
        (qw, qb), (kw, kb), (vw, vb) = (lin(f"attention.attention.{x}") for x in ("query", "key", "value"))
        ow, ob = lin("attention.output.dense")
        w1, b1 = lin("intermediate.dense")
        w2, b2 = lin("output.dense")
        n1w, n1b = lin("layernorm_before")
        n2w, n2b = lin("layernorm_after")
        last = b.add(f"block{i + 1}", "TransformerBlock",
                     {"nhead": heads, "dim_feedforward": ff, "dropout": drop, "causal": False, "norm_first": True,
                      "activation": act}, 0, y := y + STEP_Y, last,
                     {"self_attn.in_proj_weight": torch.cat([qw, kw, vw]), "self_attn.in_proj_bias": torch.cat([qb, kb, vb]),
                      "self_attn.out_proj.weight": ow, "self_attn.out_proj.bias": ob,
                      "linear1.weight": w1, "linear1.bias": b1, "linear2.weight": w2, "linear2.bias": b2,
                      "norm1.weight": n1w, "norm1.bias": n1b, "norm2.weight": n2w, "norm2.bias": n2b})
    b.add("norm", "LayerNorm", {}, 0, y := y + STEP_Y, last, {"weight": w("layernorm.weight"), "bias": w("layernorm.bias")})
    b.add("first", "SequencePool", {"mode": "first"}, 0, y := y + STEP_Y, "norm")
    has = w.has("classifier.weight")
    labels = _head_labels(config, extra, w("classifier.weight").shape[0]) if has else None
    _classifier(b, "first", 0, y + STEP_Y, labels, w("classifier.weight") if has else None, w("classifier.bias") if has else None)
    pp = extra.get("preprocessor_config.json") or {}
    return _image_info(b, size, pp.get("image_mean") or IMAGENET_MEAN, pp.get("image_std") or IMAGENET_STD, labels,
                       {"epochs": 2, "batch_size": 32, "lr": 0.0001, "optimizer": "adamw", "scheduler": "cosine",
                        "augment": True})


def _labels(config: dict) -> list[str] | None:
    i2l = config.get("id2label") or {}
    if not i2l:
        return None
    labels = [str(i2l.get(str(i), i2l.get(i, i))) for i in range(len(i2l))]
    # ImageNet names list several synonyms ("tabby, tabby cat"): the first one is enough
    return [lab.split(",")[0].strip() for lab in labels]


def _gpt2(b: _Builder, config: dict, w: _Weights, extra: dict) -> dict:
    d, heads, n = config["n_embd"], config["n_head"], config["n_layer"]
    vocab, npos = config["vocab_size"], config.get("n_positions", 1024)
    ff = config.get("n_inner") or 4 * d
    drop = float(config.get("resid_pdrop", 0.1))
    act = {"gelu_new": "gelu_tanh", "gelu_pytorch_tanh": "gelu_tanh", "gelu": "gelu", "relu": "relu"}.get(
        config.get("activation_function", "gelu_new"), "gelu_tanh")
    ctx = 64
    y = 0
    b.add("input", "Input", {"shape": [ctx], "dtype": "long"}, 0, y)
    b.add("wte", "Embedding", {"num_embeddings": vocab, "embedding_dim": d}, 0, y := y + STEP_Y, "input",
          {"weight": w("wte.weight")})
    b.add("wpe", "PositionalEmbedding", {"max_len": npos}, 0, y := y + STEP_Y, "wte", {"pos": w("wpe.weight")[None]})
    last = b.add("drop", "Dropout", {"p": float(config.get("embd_pdrop", 0.1))}, 0, y := y + STEP_Y, "wpe")
    for i in range(n):
        p = f"h.{i}"
        T = lambda name: w(f"{p}.{name}").t()  # noqa: E731  GPT-2 stores these as [in, out]; PyTorch as [out, in]
        last = b.add(f"block{i + 1}", "TransformerBlock",
                     {"nhead": heads, "dim_feedforward": ff, "dropout": drop, "causal": True, "norm_first": True,
                      "activation": act}, 0, y := y + STEP_Y, last,
                     {"self_attn.in_proj_weight": T("attn.c_attn.weight"), "self_attn.in_proj_bias": w(f"{p}.attn.c_attn.bias"),
                      "self_attn.out_proj.weight": T("attn.c_proj.weight"), "self_attn.out_proj.bias": w(f"{p}.attn.c_proj.bias"),
                      "linear1.weight": T("mlp.c_fc.weight"), "linear1.bias": w(f"{p}.mlp.c_fc.bias"),
                      "linear2.weight": T("mlp.c_proj.weight"), "linear2.bias": w(f"{p}.mlp.c_proj.bias"),
                      "norm1.weight": w(f"{p}.ln_1.weight"), "norm1.bias": w(f"{p}.ln_1.bias"),
                      "norm2.weight": w(f"{p}.ln_2.weight"), "norm2.bias": w(f"{p}.ln_2.bias")})
    b.add("ln_f", "LayerNorm", {}, 0, y := y + STEP_Y, last, {"weight": w("ln_f.weight"), "bias": w("ln_f.bias")})
    head = w("lm_head.weight") if w.has("lm_head.weight") else w("wte.weight")  # GPT-2 reuses its token table here
    b.add("lm_head", "Linear", {"out_features": vocab, "bias": False}, 0, y := y + STEP_Y, "ln_f", {"weight": head})
    b.add("output", "Output", {}, 0, y + STEP_Y, "lm_head")
    return {"kind": "text", "labels": None, "context_max": npos,
            "dataset": {"id": "stories", "context": ctx},
            "training": {"epochs": 1, "batch_size": 16, "lr": 0.0001, "optimizer": "adamw", "scheduler": "cosine",
                         "clip_grad": 1.0},
            "head": "lm_head"}


def _distilbert(b: _Builder, config: dict, w: _Weights, extra: dict) -> dict:
    d, heads, n = config["dim"], config["n_heads"], config["n_layers"]
    vocab, npos, ff = config["vocab_size"], config.get("max_position_embeddings", 512), config["hidden_dim"]
    drop = float(config.get("dropout", 0.1))
    act = config.get("activation", "gelu")
    act = act if act in ("gelu", "relu") else "gelu"
    ctx = 64
    y = 0
    e = "embeddings"
    b.add("input", "Input", {"shape": [ctx], "dtype": "long"}, 0, y)
    b.add("tokens", "Embedding", {"num_embeddings": vocab, "embedding_dim": d}, 0, y := y + STEP_Y, "input",
          {"weight": w(f"{e}.word_embeddings.weight")})
    b.add("positions", "PositionalEmbedding", {"max_len": npos}, 0, y := y + STEP_Y, "tokens",
          {"pos": w(f"{e}.position_embeddings.weight")[None]})
    b.add("emb-norm", "LayerNorm", {}, 0, y := y + STEP_Y, "positions",
          {"weight": w(f"{e}.LayerNorm.weight"), "bias": w(f"{e}.LayerNorm.bias")})
    last = b.add("emb-drop", "Dropout", {"p": drop}, 0, y := y + STEP_Y, "emb-norm")
    for i in range(n):
        p = f"transformer.layer.{i}"
        lin = lambda name: (w(f"{p}.{name}.weight"), w(f"{p}.{name}.bias"))  # noqa: E731
        (qw, qb), (kw, kb), (vw, vb) = lin("attention.q_lin"), lin("attention.k_lin"), lin("attention.v_lin")
        ow, ob = lin("attention.out_lin")
        w1, b1 = lin("ffn.lin1")
        w2, b2 = lin("ffn.lin2")
        n1w, n1b = lin("sa_layer_norm")
        n2w, n2b = lin("output_layer_norm")
        last = b.add(f"block{i + 1}", "TransformerBlock",
                     {"nhead": heads, "dim_feedforward": ff, "dropout": drop, "causal": False, "norm_first": False,
                      "activation": act}, 0, y := y + STEP_Y, last,
                     {"self_attn.in_proj_weight": torch.cat([qw, kw, vw]), "self_attn.in_proj_bias": torch.cat([qb, kb, vb]),
                      "self_attn.out_proj.weight": ow, "self_attn.out_proj.bias": ob,
                      "linear1.weight": w1, "linear1.bias": b1, "linear2.weight": w2, "linear2.bias": b2,
                      "norm1.weight": n1w, "norm1.bias": n1b, "norm2.weight": n2w, "norm2.bias": n2b})
    b.add("first", "SequencePool", {"mode": "first"}, 0, y := y + STEP_Y, last)
    labels = _labels(config) if w.has("classifier.weight") else None
    has_head = labels is not None and w.has("pre_classifier.weight")
    b.add("pre_classifier", "Linear", {"out_features": d, "bias": True}, 0, y := y + STEP_Y, "first",
          {"weight": w("pre_classifier.weight"), "bias": w("pre_classifier.bias")} if has_head else None)
    b.add("relu", "ReLU", {}, 0, y := y + STEP_Y, "pre_classifier")
    b.add("head-drop", "Dropout", {"p": float(config.get("seq_classif_dropout", 0.2))}, 0, y := y + STEP_Y, "relu")
    b.add("classifier", "Linear", {"out_features": len(labels) if has_head else 2, "bias": True}, 0, y := y + STEP_Y,
          "head-drop", {"weight": w("classifier.weight"), "bias": w("classifier.bias")} if has_head else None)
    b.add("output", "Output", {}, 0, y + STEP_Y, "classifier")
    return {"kind": "sentences", "labels": labels if has_head else None,
            "dataset": {"id": "reviews", "context": ctx},
            "training": {"epochs": 2, "batch_size": 32, "lr": 0.00003, "optimizer": "adamw", "scheduler": "cosine",
                         "clip_grad": 1.0},
            "head": "classifier"}


def _gpt_neo(b: _Builder, config: dict, w: _Weights, extra: dict) -> dict:
    """GPT-Neo (e.g. the TinyStories models): GPT-2's design, with two differences. It doesn't scale its
    attention scores down, so its query numbers are scaled up instead (the same result in Brick's
    attention); and every other block only looks back 256 positions, which changes nothing while the
    model reads at most 256 at a time."""
    d, heads, n = config["hidden_size"], config["num_heads"], config["num_layers"]
    vocab, npos = config["vocab_size"], config.get("max_position_embeddings", 2048)
    ff = config.get("intermediate_size") or 4 * d
    act = {"gelu_new": "gelu_tanh", "gelu_pytorch_tanh": "gelu_tanh", "gelu": "gelu", "relu": "relu"}.get(
        config.get("activation_function", "gelu_new"), "gelu_tanh")
    scale = math.sqrt(d // heads)
    ctx = 64
    y = 0
    b.add("input", "Input", {"shape": [ctx], "dtype": "long"}, 0, y)
    b.add("wte", "Embedding", {"num_embeddings": vocab, "embedding_dim": d}, 0, y := y + STEP_Y, "input",
          {"weight": w("wte.weight")})
    b.add("wpe", "PositionalEmbedding", {"max_len": npos}, 0, y := y + STEP_Y, "wte", {"pos": w("wpe.weight")[None]})
    last = b.add("drop", "Dropout", {"p": float(config.get("embed_dropout", 0.0))}, 0, y := y + STEP_Y, "wpe")
    for i in range(n):
        p = f"h.{i}"
        a = f"{p}.attn.attention"
        q, k, v = (w(f"{a}.{x}_proj.weight") for x in ("q", "k", "v"))
        last = b.add(f"block{i + 1}", "TransformerBlock",
                     {"nhead": heads, "dim_feedforward": ff, "dropout": float(config.get("resid_dropout", 0.0)),
                      "causal": True, "norm_first": True, "activation": act}, 0, y := y + STEP_Y, last,
                     {"self_attn.in_proj_weight": torch.cat([q * scale, k, v]), "self_attn.in_proj_bias": torch.zeros(3 * d),
                      "self_attn.out_proj.weight": w(f"{a}.out_proj.weight"), "self_attn.out_proj.bias": w(f"{a}.out_proj.bias"),
                      "linear1.weight": w(f"{p}.mlp.c_fc.weight"), "linear1.bias": w(f"{p}.mlp.c_fc.bias"),
                      "linear2.weight": w(f"{p}.mlp.c_proj.weight"), "linear2.bias": w(f"{p}.mlp.c_proj.bias"),
                      "norm1.weight": w(f"{p}.ln_1.weight"), "norm1.bias": w(f"{p}.ln_1.bias"),
                      "norm2.weight": w(f"{p}.ln_2.weight"), "norm2.bias": w(f"{p}.ln_2.bias")})
    b.add("ln_f", "LayerNorm", {}, 0, y := y + STEP_Y, last, {"weight": w("ln_f.weight"), "bias": w("ln_f.bias")})
    head = w("lm_head.weight") if w.has("lm_head.weight") else w("wte.weight")
    b.add("lm_head", "Linear", {"out_features": vocab, "bias": False}, 0, y := y + STEP_Y, "ln_f", {"weight": head})
    b.add("output", "Output", {}, 0, y + STEP_Y, "lm_head")
    return {"kind": "text", "labels": None, "context_max": min(npos, int(config.get("window_size") or npos)),
            "dataset": {"id": "stories", "context": ctx},
            "training": {"epochs": 1, "batch_size": 32, "lr": 0.0003, "optimizer": "adamw", "scheduler": "cosine",
                         "clip_grad": 1.0},
            "head": "lm_head"}


def _ln(w: _Weights, prefix: str) -> dict:
    """Layer Norm numbers, named weight/bias (or gamma/beta in older checkpoints)."""
    if w.has(f"{prefix}.weight"):
        return {"weight": w(f"{prefix}.weight"), "bias": w(f"{prefix}.bias")}
    return {"weight": w(f"{prefix}.gamma"), "bias": w(f"{prefix}.beta")}


def _bert(b: _Builder, config: dict, w: _Weights, extra: dict) -> dict:
    """BERT: DistilBERT's design plus two things. Each token also gets a "which sentence" vector; with one
    sentence it's always the same one, so it's added into the position numbers. And the first token
    passes through one more Linear and Tanh (the "pooler") before the answer."""
    d, heads, n, ff = config["hidden_size"], config["num_attention_heads"], config["num_hidden_layers"], config["intermediate_size"]
    vocab, npos = config["vocab_size"], config.get("max_position_embeddings", 512)
    drop = float(config.get("hidden_dropout_prob", 0.1))
    act = config.get("hidden_act", "gelu")
    act = act if act in ("gelu", "relu") else "gelu"
    ctx = 64
    e = "embeddings"
    pos = w(f"{e}.position_embeddings.weight")
    if w.has(f"{e}.token_type_embeddings.weight"):
        pos = pos + w(f"{e}.token_type_embeddings.weight")[0]
    y = 0
    b.add("input", "Input", {"shape": [ctx], "dtype": "long"}, 0, y)
    b.add("tokens", "Embedding", {"num_embeddings": vocab, "embedding_dim": d}, 0, y := y + STEP_Y, "input",
          {"weight": w(f"{e}.word_embeddings.weight")})
    b.add("positions", "PositionalEmbedding", {"max_len": npos}, 0, y := y + STEP_Y, "tokens", {"pos": pos[None]})
    b.add("emb-norm", "LayerNorm", {}, 0, y := y + STEP_Y, "positions", _ln(w, f"{e}.LayerNorm"))
    last = b.add("emb-drop", "Dropout", {"p": drop}, 0, y := y + STEP_Y, "emb-norm")
    for i in range(n):
        p = f"encoder.layer.{i}"
        lin = lambda name: (w(f"{p}.{name}.weight"), w(f"{p}.{name}.bias"))  # noqa: E731
        (qw, qb), (kw, kb), (vw, vb) = (lin(f"attention.self.{x}") for x in ("query", "key", "value"))
        ow, ob = lin("attention.output.dense")
        w1, b1 = lin("intermediate.dense")
        w2, b2 = lin("output.dense")
        n1, n2 = _ln(w, f"{p}.attention.output.LayerNorm"), _ln(w, f"{p}.output.LayerNorm")
        last = b.add(f"block{i + 1}", "TransformerBlock",
                     {"nhead": heads, "dim_feedforward": ff, "dropout": drop, "causal": False, "norm_first": False,
                      "activation": act}, 0, y := y + STEP_Y, last,
                     {"self_attn.in_proj_weight": torch.cat([qw, kw, vw]), "self_attn.in_proj_bias": torch.cat([qb, kb, vb]),
                      "self_attn.out_proj.weight": ow, "self_attn.out_proj.bias": ob,
                      "linear1.weight": w1, "linear1.bias": b1, "linear2.weight": w2, "linear2.bias": b2,
                      "norm1.weight": n1["weight"], "norm1.bias": n1["bias"], "norm2.weight": n2["weight"], "norm2.bias": n2["bias"]})
    b.add("first", "SequencePool", {"mode": "first"}, 0, y := y + STEP_Y, last)
    pooled = w.has("pooler.dense.weight")
    b.add("pooler", "Linear", {"out_features": d, "bias": True}, 0, y := y + STEP_Y, "first",
          {"weight": w("pooler.dense.weight"), "bias": w("pooler.dense.bias")} if pooled else None)
    b.add("tanh", "Tanh", {}, 0, y := y + STEP_Y, "pooler")
    b.add("head-drop", "Dropout", {"p": float(config.get("classifier_dropout") or drop)}, 0, y := y + STEP_Y, "tanh")
    has = w.has("classifier.weight")
    labels = _labels(config) if has else None
    if labels and len(labels) != w("classifier.weight").shape[0]:
        labels = None
    b.add("classifier", "Linear", {"out_features": len(labels) if labels else 2, "bias": True}, 0, y := y + STEP_Y,
          "head-drop", {"weight": w("classifier.weight"), "bias": w("classifier.bias")} if labels else None)
    b.add("output", "Output", {}, 0, y + STEP_Y, "classifier")
    return {"kind": "sentences", "labels": labels,
            "dataset": {"id": "reviews", "context": ctx},
            "training": {"epochs": 2, "batch_size": 32, "lr": 0.0001, "optimizer": "adamw", "scheduler": "cosine",
                         "clip_grad": 1.0},
            "head": "classifier"}


CONVERTERS = {"resnet": (_resnet, ("resnet.", "")), "timm_resnet": (_timm_resnet, ("",)),
              "timm_mobilenetv2": (_timm_mobilenetv2, ("",)), "vit": (_vit, ("vit.", "")),
              "gpt2": (_gpt2, ("transformer.", "")), "gpt_neo": (_gpt_neo, ("transformer.", "")),
              "distilbert": (_distilbert, ("distilbert.", "")), "bert": (_bert, ("bert.", ""))}


def _convert(repo: str, key: str, family: str, config: dict, weights: Path, extra: dict, size: int) -> None:
    from safetensors.torch import save_file

    fn, prefixes = CONVERTERS[family]
    b = _Builder(key)
    w = _Weights(weights, prefixes)
    info = fn(b, config, w, extra)
    out = _dir(key)
    if "tokenizer" in extra:
        shutil.copy(extra["tokenizer"], out / "tokenizer.json")
        info["dataset"]["tokenizer"] = key
    save_file(b.tensors, str(out / "weights.safetensors"))
    featured = next((f for f in FEATURED if f["repo"] == repo), None)
    name = featured["name"] if featured else repo.split("/")[-1]
    m = {"key": key, "repo": repo, "name": name, "family": family, "converter": CONVERTER, "bytes": size,
         "description": featured["description"] if featured else "", "source": extra.get("source"),
         "params": int(sum(t.numel() for k, t in b.tensors.items() if t.is_floating_point() and "running_" not in k)),
         "opened": time.time(), "graph": b.graph(), **info}
    (out / "model.json").write_text(json.dumps(m))
    _forget(key)


# ---------------------------------------------------------------- using the learned numbers
_handles: OrderedDict[str, object] = OrderedDict()
_shapes: dict[str, dict[str, tuple]] = {}
_handles_lock = threading.Lock()


def _forget(key: str) -> None:
    with _handles_lock:
        _handles.pop(key, None)
        _shapes.pop(key, None)


def _open(key: str):
    from safetensors import safe_open

    with _handles_lock:
        if key in _handles:
            _handles.move_to_end(key)
            return _handles[key]
    path = _dir(key) / "weights.safetensors"
    if not path.exists() or not meta(key):
        return None
    f = safe_open(str(path), framework="pt")
    with _handles_lock:
        _handles[key] = f
        while len(_handles) > 4:
            _handles.popitem(last=False)
    return f


def stored_shapes(key: str) -> dict[str, tuple]:
    """'<brick id>/<name>' -> shape, read from the file's header without loading any numbers."""
    with _handles_lock:
        if key in _shapes:
            return _shapes[key]
    f = _open(key)
    shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()} if f else {}
    with _handles_lock:
        _shapes[key] = shapes
    return shapes


def _fits(key: str, nid: str, module: torch.nn.Module) -> str:
    """'kept' when the stored numbers fit the brick as it is now, else why not."""
    shapes = stored_shapes(key)
    if not shapes:
        return "gone"
    pre = nid + "/"
    have = {k[len(pre):]: s for k, s in shapes.items() if k.startswith(pre)}
    want = {k: tuple(v.shape) for k, v in module.state_dict().items()}
    if not have:
        return "gone"
    if set(have) != set(want) or any(have[k] != want[k] for k in want):
        return "resized"
    return "kept"


def fits(key: str, nid: str, module: torch.nn.Module) -> bool:
    return _fits(key, nid, module) == "kept"


def apply(steps: list, graph: dict, load: bool = True) -> dict[str, dict]:
    """Copy the downloaded numbers into every brick they still fit (with `load`; without, only check).
    Returns brick id -> {"from": model name, "state": kept | resized | gone}."""
    nodes = {n["id"]: n for n in graph.get("nodes", [])}
    names: dict[str, str] = {}
    report: dict[str, dict] = {}
    for s in steps:
        key = (nodes.get(s.node_id) or {}).get("pretrained")
        if not key or s.module is None:
            continue
        if key not in names:
            m = meta(key)
            names[key] = m["name"] if m else key
        state = _fits(key, s.node_id, s.module)
        report[s.node_id] = {"from": names[key], "state": state}
        if state != "kept" or not load:
            continue
        f = _open(key)
        pre = s.node_id + "/"
        sd = {k[len(pre):]: f.get_tensor(k) for k in f.keys() if k.startswith(pre)}
        with torch.no_grad():
            s.module.load_state_dict(sd)
    return report


def own_labels(graph: dict, out_dim: int | None) -> tuple[list[str], str] | None:
    """When the Output still comes straight from a downloaded model's own last layer, that model's
    answers (e.g. ImageNet's 1,000 kinds of things) and its name."""
    out = next((n for n in graph.get("nodes", []) if n.get("type") == "Output"), None)
    if not out:
        return None
    src = next((e["source"] for e in graph.get("edges", []) if e.get("target") == out["id"]), None)
    node = next((n for n in graph.get("nodes", []) if n["id"] == src), None)
    key = (node or {}).get("pretrained")
    m = meta(key) if key else None
    if not m or not m.get("labels") or node["id"] != m.get("head") or len(m["labels"]) != out_dim:
        return None
    return m["labels"], m["name"]


def tokenizer_path(key: str) -> Path | None:
    p = _dir(key) / "tokenizer.json"
    return p if p.exists() else None


def project(repo_or_key: str) -> dict:
    """A new project that starts from the downloaded model."""
    key = key_for(repo_or_key) if "/" in repo_or_key else repo_or_key
    m = meta(key)
    if not m:
        raise Unsupported("Download the model first.")
    return {"name": m["name"], "template": f"model:{key}", "graph": m["graph"], "dataset": m["dataset"],
            "training": m["training"]}
