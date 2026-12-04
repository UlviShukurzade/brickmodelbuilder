"""HTTP API for the Brick editor (and static hosting of the built frontend)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from . import backprop, datasets, deploy, hub, live, preview, store, templates  # noqa: E402
from .codegen import generate_code  # noqa: E402
from .graph import CompileError, analyze  # noqa: E402
from .layers import catalog  # noqa: E402
from .trainer import DEFAULT_CONFIG, available_devices, manager  # noqa: E402

app = FastAPI(title="Brick", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def bad(msg: str, code: int = 400):
    raise HTTPException(code, msg)


# ---------------------------------------------------------------- meta
@app.get("/api/system")
def system():
    return {"torch": torch.__version__, "devices": available_devices(), "defaults": DEFAULT_CONFIG,
            "data_dir": str(store.DATA_DIR)}


@app.get("/api/catalog")
def get_catalog():
    return catalog()


@app.get("/api/templates")
def get_templates():
    return templates.list_templates()


# ---------------------------------------------------------------- graph tools
class GraphReq(BaseModel):
    graph: dict
    dataset: dict | None = None


def _dataset_shapes(ds: dict | None):
    if not ds or not ds.get("id"):
        return None
    try:
        return datasets.describe(ds)
    except Exception:
        return None


def _check(graph: dict, info: dict | None) -> dict:
    """Shape analysis plus the checks that depend on the dataset."""
    res = analyze(graph, expected_output=tuple(info["output_shape"]) if info else None)
    if info:
        res["dataset"] = info
        _softmax_hint(graph, res, info)
        _own_answers(graph, res, info)
        if info.get("vocab_size"):
            _vocab_check(graph, res, info)
        if info.get("task") == "next_token":
            _text_checks(graph, res, info)
        res["ok"] = not res["issues"] and not any(v.get("error") for v in res["nodes"].values())
    return res


def _own_answers(graph: dict, res: dict, info: dict) -> None:
    """A downloaded model whose last brick still gives its own answers (e.g. ImageNet's 1,000 kinds of
    things) isn't broken: it works, it just answers a different question. Say how to fine-tune it."""
    out = next((n for n in graph["nodes"] if n["type"] == "Output"), None)
    rep = res["nodes"].get(out["id"]) if out else None
    shape, want = (rep or {}).get("shape"), info["output_shape"]
    if not rep or not rep.get("error") or not shape or len(shape) != 1 or shape == want:
        return
    own = hub.own_labels(graph, shape[-1])
    if own:
        rep["error"] = None
        rep["warning"] = (f"Still answers with {own[1]}'s own {len(own[0]):,} labels. To teach it {info['name']}'s "
                          f"{want[-1]} classes, set the last Linear to {want[-1]} units: only that brick starts fresh, "
                          f"the rest keeps what it learned.")
        res["fine_tune"] = {"model": own[1], "labels": len(own[0]), "classes": want[-1]}


def _vocab_check(graph: dict, res: dict, info: dict) -> None:
    vocab = info["vocab_size"]
    units = f"word pieces ({info['tokenizer']}'s tokens)" if info.get("tokenizer") else "different characters"
    for n in graph["nodes"]:
        rep = res["nodes"].get(n["id"])
        if not rep or rep.get("error") or rep.get("shape") is None or n["type"] != "Embedding":
            continue
        if int((n.get("params") or {}).get("num_embeddings", 0)) < vocab:
            rep["error"] = (f"{info['name']} uses {vocab:,} {units}, but this Embedding only has room for "
                            f"{(n.get('params') or {}).get('num_embeddings')}. Set Vocabulary size to {vocab}.")


@app.post("/api/analyze")
def post_analyze(req: GraphReq):
    return _check(req.graph, _dataset_shapes(req.dataset))


def _text_checks(graph: dict, res: dict, info: dict) -> None:
    """Language models: no layer may peek at the next character (or word piece)."""
    for n in graph["nodes"]:
        rep = res["nodes"].get(n["id"])
        if not rep or rep.get("error") or rep.get("shape") is None:
            continue  # broken or not part of the model
        p = n.get("params") or {}
        err = None
        if n["type"] in ("SelfAttention", "TransformerBlock") and not p.get("causal"):
            err = ("Turn on Causal. When predicting the next character, each position must not see the characters "
                   "after it, or the model just copies the answer and learns nothing.")
        elif n["type"] in ("LSTM", "GRU") and p.get("bidirectional"):
            err = "Turn off Bidirectional. A backwards pass would let the model see the next character it should predict."
        if err:
            rep["error"] = err
            res["ok"] = False


def _softmax_hint(graph: dict, res: dict, info: dict) -> None:
    if info.get("task") not in ("classification", "next_token"):
        return
    out = next((n for n in graph["nodes"] if n["type"] == "Output"), None)
    if not out:
        return
    feeding = [e["source"] for e in graph.get("edges", []) if e.get("target") == out["id"]]
    types = {n["id"]: n["type"] for n in graph["nodes"]}
    for src in feeding:
        if types.get(src) in ("Softmax", "Sigmoid") and not res["nodes"].get(src, {}).get("error"):
            what = "classification" if info["task"] == "classification" else "language models"
            res["nodes"][src]["warning"] = (f"Remove this for {what}: training already applies softmax inside "
                                            "the loss, and probabilities are added automatically at prediction time.")


class PreviewReq(BaseModel):
    graph: dict
    dataset: dict | None = None
    index: int = 0
    seed: int = 0
    text: str | None = None
    download: bool = False


@app.post("/api/preview")
def post_preview(req: PreviewReq):
    """Run one example through the (untrained) model and show what each brick does to it."""
    try:
        return preview.run(req.graph, req.dataset or {}, req.index, req.seed, req.text, req.download)
    except preview.NeedsDownload as e:
        return {"needs_download": True, "message": str(e)}
    except ValueError as e:
        bad(str(e))
    except Exception as e:
        bad(f"Preview failed: {type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}")


class LiveReq(PreviewReq):
    session: str
    steps: int = 0
    config: dict | None = None
    race: dict | None = None  # another graph that learns alongside, for comparison


@app.post("/api/live")
def post_live(req: LiveReq):
    """Watch it learn: train a few more steps right in the editor (or none, to just look),
    then show one example flowing through the model as it is now."""
    try:
        return live.step(req.session, req.graph, req.dataset or {}, req.seed, req.steps, req.config,
                         req.index, req.text, req.download, req.race)
    except preview.NeedsDownload as e:
        return {"needs_download": True, "message": str(e)}
    except ValueError as e:
        bad(str(e))
    except Exception as e:
        bad(f"Live training failed: {type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}")


class BackpropReq(LiveReq):
    lr: float = 0.03
    apply: bool = False


@app.post("/api/backprop")
def post_backprop(req: BackpropReq):
    """One learning step, slowly: how the error travels back through every brick for the example
    being looked at, and how each brick's weights would change. With `apply`, take the step."""
    try:
        return backprop.step(req.session, req.graph, req.dataset or {}, req.seed, req.config, req.index, req.text,
                             req.lr, req.apply, req.download)
    except preview.NeedsDownload as e:
        return {"needs_download": True, "message": str(e)}
    except ValueError as e:
        bad(str(e))
    except Exception as e:
        bad(f"The way back failed: {type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}")


@app.delete("/api/live/{session}")
def delete_live(session: str):
    live.forget(session)
    return {"ok": True}


@app.post("/api/codegen", response_class=PlainTextResponse)
def post_codegen(req: GraphReq):
    try:
        return generate_code(req.graph)
    except CompileError as e:
        bad("Fix the errors in the graph first: " + str(e))


# ---------------------------------------------------------------- projects
@app.get("/api/projects")
def projects():
    return store.list_projects()


@app.post("/api/projects")
def create_project(body: dict = Body(...)):
    tid = body.get("template", "blank")
    try:
        t = templates.get_template(tid)
    except KeyError:
        bad(f"Unknown template '{tid}'")
    project = {
        "name": body.get("name") or t["name"],
        "template": tid,
        "graph": t["graph"],
        "dataset": t["dataset"],
        "training": {**DEFAULT_CONFIG, **t["training"]},
    }
    return store.save_project(project)


@app.post("/api/projects/from-model")
def create_project_from_model(body: dict = Body(...)):
    """A new project that starts from a downloaded model, every brick carrying what it learned."""
    try:
        p = hub.project(body.get("model") or "")
    except hub.Unsupported as e:
        bad(str(e))
    p["training"] = {**DEFAULT_CONFIG, **p["training"]}
    return store.save_project(p)


# ---------------------------------------------------------------- downloaded models
@app.get("/api/models")
def get_models():
    return hub.list_models()


@app.post("/api/models")
def download_model(body: dict = Body(...)):
    """Start downloading a model from Hugging Face (poll GET /api/models/status to follow it)."""
    try:
        return hub.start(body.get("repo") or "")
    except hub.Unsupported as e:
        bad(str(e))


@app.get("/api/models/status")
def model_status(repo: str):
    return {"repo": repo, "key": hub.key_for(repo), **hub.status(repo)}


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    return store.get_project(pid) or bad("Project not found", 404)


@app.put("/api/projects/{pid}")
def put_project(pid: str, body: dict = Body(...)):
    existing = store.get_project(pid) or bad("Project not found", 404)
    existing.update({k: v for k, v in body.items() if k in ("name", "graph", "dataset", "training")})
    return store.save_project(existing)


@app.delete("/api/projects/{pid}")
def del_project(pid: str):
    store.delete_project(pid)
    return {"ok": True}


# ---------------------------------------------------------------- datasets
@app.get("/api/datasets")
def get_datasets():
    return datasets.list_datasets()


@app.post("/api/datasets/describe")
def describe_dataset(cfg: dict = Body(...)):
    try:
        return datasets.describe(cfg)
    except ValueError as e:
        bad(str(e))


@app.post("/api/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > 500 * 1024 * 1024:
        bad("File is larger than 500 MB.")
    try:
        return datasets.save_upload(file.filename or "upload", data)
    except ValueError as e:
        bad(str(e))


@app.get("/api/datasets/upload/{uid}")
def get_upload(uid: str):
    p = datasets.UPLOAD_DIR / f"{uid}.json"
    return store.read_json(p) or bad("Upload not found", 404)


@app.delete("/api/datasets/{did:path}")
def delete_dataset(did: str):
    datasets.delete_upload(did)
    return {"ok": True}


# ---------------------------------------------------------------- training runs
class RunReq(BaseModel):
    project_id: str
    graph: dict | None = None
    dataset: dict | None = None
    config: dict | None = None


@app.post("/api/runs")
def start_run(req: RunReq):
    project = store.get_project(req.project_id) or bad("Project not found", 404)
    graph = req.graph or project["graph"]
    ds = req.dataset or project.get("dataset")
    if not ds or not ds.get("id"):
        bad("Pick a dataset first.")
    info = _dataset_shapes(ds) or bad("Couldn't read that dataset.")
    res = _check(graph, info)
    if not res["ok"]:
        msgs = res["issues"] + [v["error"] for v in res["nodes"].values() if v.get("error")]
        bad("Fix the model first: " + " ".join(msgs[:3]))
    if res.get("fine_tune"):
        out = next(n["id"] for n in graph["nodes"] if n["type"] == "Output")
        bad(res["nodes"][out]["warning"])
    cfg = {**DEFAULT_CONFIG, **(project.get("training") or {}), **(req.config or {})}
    run = manager.start(project, graph, ds, cfg)
    return run.summary()


@app.get("/api/runs")
def list_runs(project_id: str | None = None):
    return manager.list(project_id)


@app.get("/api/runs/{rid}")
def get_run(rid: str, since_step: int = 0, since_log: int = 0):
    return manager.get_state(rid, since_step, since_log) or bad("Run not found", 404)


@app.post("/api/runs/{rid}/stop")
def stop_run(rid: str):
    return {"ok": manager.stop(rid)}


@app.delete("/api/runs/{rid}")
def delete_run(rid: str):
    for name, d in list(store.get_deployments().items()):
        if d["run_id"] == rid:
            deploy.undeploy(name)
    manager.delete(rid)
    return {"ok": True}


@app.get("/api/runs/{rid}/export/{fmt}")
def export(rid: str, fmt: str, name: str = "model"):
    try:
        if fmt == "pytorch":
            return PlainTextResponse(deploy.export_pytorch(rid), headers=_attach(f"{deploy.slug(name)}.py"))
        if fmt == "weights":
            return FileResponse(store.RUNS / rid / "model.pt", filename=f"{deploy.slug(name)}_weights.pt")
        if fmt == "torchscript":
            return Response(deploy.export_torchscript(rid), media_type="application/octet-stream",
                            headers=_attach(f"{deploy.slug(name)}.torchscript.pt"))
        if fmt == "onnx":
            return Response(deploy.export_onnx(rid), media_type="application/octet-stream",
                            headers=_attach(f"{deploy.slug(name)}.onnx"))
        if fmt == "bundle":
            return Response(deploy.export_bundle(rid, name), media_type="application/zip",
                            headers=_attach(f"{deploy.slug(name)}-deploy.zip"))
    except (ValueError, FileNotFoundError) as e:
        bad(str(e))
    except Exception as e:
        bad(f"Export failed: {type(e).__name__}: {str(e).splitlines()[0][:300]}")
    bad(f"Unknown format '{fmt}'")


def _attach(filename: str) -> dict:
    return {"Content-Disposition": f'attachment; filename="{filename}"'}


# ---------------------------------------------------------------- deployments
@app.get("/api/deployments")
def deployments():
    out = []
    for name, d in store.get_deployments().items():
        state = manager.get_state(d["run_id"]) or {}
        spec = store.read_json(store.RUNS / d["run_id"] / "spec.json") or {}
        out.append({"name": name, **d, "project_name": state.get("project_name"), "best": state.get("best"),
                    "dataset_name": state.get("dataset_name"), "spec": _public_spec(spec),
                    "example": deploy.input_example(spec) if spec else None, "url": f"/api/deployments/{name}/predict"})
    return sorted(out, key=lambda d: d.get("created", 0), reverse=True)


def _public_spec(spec: dict) -> dict:
    keep = ("kind", "task", "class_names", "input_shape", "input_dtype", "channels", "size", "background", "shape", "target",
            "prompt", "context", "tokenizer")
    out = {k: spec.get(k) for k in keep if k in spec}
    if spec.get("kind") == "tabular":
        out["numeric"] = {k: v for k, v in spec["numeric"].items()}
        out["categorical"] = spec["categorical"]
    return out


@app.post("/api/deployments")
def create_deployment(body: dict = Body(...)):
    rid = body.get("run_id") or bad("run_id is required")
    try:
        return deploy.deploy(rid, body.get("name") or "model")
    except ValueError as e:
        bad(str(e))


@app.delete("/api/deployments/{name}")
def delete_deployment(name: str):
    deploy.undeploy(name)
    return {"ok": True}


@app.post("/api/deployments/{name}/predict")
def predict(name: str, body: dict = Body(...)):
    if "inputs" not in body:
        bad('Send JSON like {"inputs": ...}')
    try:
        return deploy.predict_deployment(name, body["inputs"])
    except KeyError:
        bad(f"No deployment named '{name}'", 404)
    except Exception as e:
        bad(f"Couldn't use that input: {e}")


@app.post("/api/deployments/{name}/predict/image")
async def predict_image(name: str, file: UploadFile = File(...)):
    try:
        return deploy.predict_deployment(name, await file.read())
    except KeyError:
        bad(f"No deployment named '{name}'", 404)
    except Exception as e:
        bad(f"Couldn't use that image: {e}")


# ---------------------------------------------------------------- frontend
DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> Any:
        f = DIST / path
        if path and f.is_file():
            return FileResponse(f)
        # always check for a newer index.html, so a rebuilt editor shows up on the next reload
        # (the scripts it points to have hashed names and can be cached)
        return FileResponse(DIST / "index.html", headers={"Cache-Control": "no-cache"})
else:
    @app.get("/", include_in_schema=False)
    def root():
        return JSONResponse({"message": "Brick API is running. Start the frontend with `npm run dev` in frontend/."})
