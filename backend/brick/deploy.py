"""Use trained models: live prediction endpoints, file exports and deploy bundles."""

from __future__ import annotations

import inspect
import io
import json
import re
import threading
import time
import zipfile
from pathlib import Path

import torch

from . import preprocess
from .codegen import generate_code
from .graph import build_model
from .store import RUNS, get_deployments, read_json, set_deployments


class Predictor:
    def __init__(self, run_id: str):
        d = RUNS / run_id
        if not (d / "model.pt").exists():
            raise ValueError("This run has no saved model (it didn't finish an epoch).")
        self.run_id = run_id
        self.graph = read_json(d / "graph.json")
        self.spec = read_json(d / "spec.json")
        self.model, _, _ = build_model(self.graph, tuple(self.spec["input_shape"]), self.spec["input_dtype"], pretrained=False)
        self.model.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
        self.model.eval()
        self.lock = threading.Lock()

    def predict(self, inputs) -> dict:
        t0 = time.perf_counter()
        if self.spec["kind"] == "text":  # language model: write a continuation of each prompt
            with self.lock:
                preds, single = preprocess.complete(self.model, inputs, self.spec)
        else:
            x, single = preprocess.prepare(inputs, self.spec)
            t0 = time.perf_counter()
            with self.lock, torch.no_grad():
                out = self.model(x)
            preds = preprocess.postprocess(out, self.spec)
        res = {"predictions": preds, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
        if single:
            res["prediction"] = preds[0]
        return res


_cache: dict[str, Predictor] = {}


def predictor(run_id: str) -> Predictor:
    if run_id not in _cache:
        _cache[run_id] = Predictor(run_id)
    return _cache[run_id]


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s[:40] or "model"


def deploy(run_id: str, name: str) -> dict:
    name = slug(name)
    predictor(run_id)  # loads & validates now so failures show up immediately
    deps = get_deployments()
    deps[name] = {"run_id": run_id, "created": time.time(), "calls": deps.get(name, {}).get("calls", 0)}
    set_deployments(deps)
    return {"name": name, **deps[name]}


def undeploy(name: str) -> None:
    deps = get_deployments()
    gone = deps.pop(name, None)
    set_deployments(deps)
    # free the model's memory unless another endpoint still serves the same trained model
    if gone and not any(d["run_id"] == gone["run_id"] for d in deps.values()):
        _cache.pop(gone["run_id"], None)


def predict_deployment(name: str, inputs) -> dict:
    deps = get_deployments()
    if name not in deps:
        raise KeyError(name)
    res = predictor(deps[name]["run_id"]).predict(inputs)
    deps[name]["calls"] = deps[name].get("calls", 0) + 1
    deps[name]["last_call"] = time.time()
    set_deployments(deps)
    return res


def input_example(spec: dict):
    kind = spec["kind"]
    if kind == "tabular":
        ex = {c: round(m, 3) for c, (m, _s) in list(spec["numeric"].items())}
        ex.update({c: cats[0] for c, cats in spec["categorical"].items() if cats})
        return ex
    if kind == "image":
        return "data:image/png;base64,<...>"
    if kind == "tokens":
        return [1] * spec["input_shape"][0]
    if kind == "text":
        return {"prompt": spec.get("prompt", ""), "max_new_tokens": 200, "temperature": 0.8}
    if kind == "sentences":
        return spec.get("prompt") or "I loved it."
    shape = spec["shape"]
    if len(shape) == 1:
        return [0.0] * shape[0]
    return [[0.0] * shape[1] for _ in range(shape[0])]


# ---------------------------------------------------------------- exports
def export_pytorch(run_id: str) -> str:
    d = RUNS / run_id
    spec = read_json(d / "spec.json")
    return generate_code(read_json(d / "graph.json"), tuple(spec["input_shape"]), spec["input_dtype"])


def export_torchscript(run_id: str) -> bytes:
    p = predictor(run_id)
    shape = tuple(p.spec["input_shape"])
    ex = torch.zeros((1, *shape), dtype=torch.long if p.spec["input_dtype"] == "long" else torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(p.model, ex, check_trace=False)
    buf = io.BytesIO()
    torch.jit.save(traced, buf)
    return buf.getvalue()


def export_onnx(run_id: str) -> bytes:
    import tempfile

    p = predictor(run_id)
    shape = tuple(p.spec["input_shape"])
    ex = torch.zeros((1, *shape), dtype=torch.long if p.spec["input_dtype"] == "long" else torch.float32)
    ex = torch.cat([ex, ex])  # batch of 2: a batch of 1 would get baked in as a constant
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.onnx"
        try:
            torch.onnx.export(p.model, (ex,), str(path), input_names=["input"], output_names=["output"],
                              dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=4096)}}, dynamo=True,
                              external_data=False)
        except TypeError:
            torch.onnx.export(p.model, (ex,), str(path), input_names=["input"], output_names=["output"],
                              dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}})
        return path.read_bytes()


SERVE_PY = '''"""Standalone prediction server for a model built with Brick.

    pip install -r requirements.txt
    uvicorn serve:app --host 0.0.0.0 --port 8080

POST /predict  {"inputs": ...}   (JSON)
POST /predict/image              (multipart file upload, image models only)

Text models take a prompt and write a continuation:
POST /predict  {"inputs": {"prompt": "Once upon a time", "max_new_tokens": 200, "temperature": 0.8}}
"""

import json
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

import preprocess
from model import BrickModel

HERE = Path(__file__).parent
SPEC = json.loads((HERE / "preprocess.json").read_text())

model = BrickModel()
model.load_state_dict(torch.load(HERE / "weights.pt", map_location="cpu", weights_only=True))
model.eval()

app = FastAPI(title=__TITLE__)


class Request(BaseModel):
    inputs: object


def run(inputs):
    if SPEC["kind"] == "text":
        try:
            preds, single = preprocess.complete(model, inputs, SPEC)
        except Exception as e:
            raise HTTPException(400, f"Bad input: {e}")
        return {"prediction": preds[0]} if single else {"predictions": preds}
    try:
        x, single = preprocess.prepare(inputs, SPEC)
    except Exception as e:
        raise HTTPException(400, f"Bad input: {e}")
    with torch.no_grad():
        preds = preprocess.postprocess(model(x), SPEC)
    return {"prediction": preds[0]} if single else {"predictions": preds}


@app.get("/")
def info():
    return {"model": __TITLE__, "task": SPEC.get("task"), "input": SPEC.get("kind"),
            "classes": SPEC.get("class_names"), "example": __EXAMPLE__}


@app.post("/predict")
def predict(req: Request):
    return run(req.inputs)


@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    if SPEC["kind"] != "image":
        raise HTTPException(400, "This model does not take images.")
    return run(await file.read())
'''

DOCKERFILE = """FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY . .
EXPOSE 8080
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8080"]
"""

REQUIREMENTS = """torch
numpy
pillow
fastapi
uvicorn
python-multipart
"""


def export_bundle(run_id: str, name: str) -> bytes:
    p = predictor(run_id)
    d = RUNS / run_id
    run = read_json(d / "run.json") or {}
    title = json.dumps(name)
    example = input_example(p.spec)
    serve = SERVE_PY.replace("__TITLE__", title).replace("__EXAMPLE__", repr(example))
    best = run.get("best") or {}
    metric = (f"validation perplexity {best['val_ppl']:.2f}" if "val_ppl" in best
              else f"validation accuracy {best['val_acc'] * 100:.1f}%" if "val_acc" in best
              else f"validation loss {best.get('val_loss', 0):.4f}")
    req_example = json.dumps({"inputs": example}) if p.spec["kind"] != "image" else None
    readme = f"""# {name}

Built and trained with Brick — {run.get('dataset_name') or 'custom data'}, {metric}.

## Run locally

```bash
pip install -r requirements.txt
uvicorn serve:app --port 8080
```

## Run with Docker

```bash
docker build -t {slug(name)} .
docker run -p 8080:8080 {slug(name)}
```

## Call it

"""
    if req_example:
        readme += f"""```bash
curl -X POST localhost:8080/predict -H 'Content-Type: application/json' \\
  -d '{req_example}'
```
"""
    else:
        readme += """```bash
curl -X POST localhost:8080/predict/image -F file=@picture.png
```
"""
    readme += """
## Files

- `model.py` — the network as plain PyTorch code (`BrickModel`)
- `weights.pt` — trained weights (`model.load_state_dict(torch.load("weights.pt"))`)
- `preprocess.py` / `preprocess.json` — the exact input preprocessing used in training
- `model.torchscript.pt` — the same model as TorchScript, loadable without Python source
- `serve.py` — FastAPI prediction server
"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("model.py", export_pytorch(run_id))
        z.write(d / "model.pt", "weights.pt")
        z.writestr("preprocess.json", json.dumps(p.spec, indent=1))
        z.writestr("preprocess.py", inspect.getsource(preprocess))
        z.writestr("serve.py", serve)
        z.writestr("requirements.txt", REQUIREMENTS + ("tokenizers\n" if p.spec.get("tokenizer") else ""))
        if p.spec.get("tokenizer"):  # a downloaded model reads word pieces with its own tokenizer
            key = p.spec["tokenizer"]
            z.write(Path(preprocess.TOKENIZER_HOME) / key / "tokenizer.json", f"{key}/tokenizer.json")
        z.writestr("Dockerfile", DOCKERFILE)
        z.writestr("README.md", readme)
        try:
            z.writestr("model.torchscript.pt", export_torchscript(run_id))
        except Exception:
            pass
    return buf.getvalue()
