import io
import os
import sys
import tempfile
import time
import zipfile

os.environ["BRICK_DATA"] = tempfile.mkdtemp(prefix="brick-test-")

import torch  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from brick.codegen import generate_code  # noqa: E402
from brick.graph import analyze, build_model  # noqa: E402
from brick.server import app  # noqa: E402
from brick.templates import list_templates  # noqa: E402

client = TestClient(app)


def wait(rid: str, timeout: float = 120) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = client.get(f"/api/runs/{rid}").json()
        if s["status"] in ("completed", "failed", "stopped"):
            return s
        time.sleep(0.2)
    raise TimeoutError(rid)


def test_templates_compile_and_codegen_matches():
    for t in list_templates():
        if t["id"] == "blank":
            continue
        g = t["graph"]
        a = analyze(g)
        assert a["ok"], (t["id"], a)
        inp = next(n for n in g["nodes"] if n["type"] == "Input")["params"]
        model, _, _ = build_model(g, tuple(inp["shape"]), inp["dtype"])
        code = generate_code(g)
        ns: dict = {}
        exec(compile(code.replace('if __name__ == "__main__":', "if False:"), "gen", "exec"), ns)
        gen = ns["BrickModel"]()
        gen.load_state_dict(model.state_dict())  # same parameter names and shapes
        model.eval(), gen.eval()
        x = torch.randint(0, 20, (3, *inp["shape"])) if inp["dtype"] == "long" else torch.randn(3, *inp["shape"])
        assert torch.allclose(model(x), gen(x), atol=1e-5), t["id"]


def test_train_deploy_predict_export_spirals():
    p = client.post("/api/projects", json={"template": "spirals"}).json()
    r = client.post("/api/runs", json={"project_id": p["id"], "config": {"epochs": 40, "lr": 0.01}}).json()
    s = wait(r["id"])
    assert s["status"] == "completed", s
    assert s["best"]["val_acc"] > 0.9, s["best"]
    assert "boundary" in s["insights"] and "confusion" in s["insights"]

    d = client.post("/api/deployments", json={"run_id": r["id"], "name": "Spiral Model"}).json()
    assert d["name"] == "spiral-model"
    pred = client.post("/api/deployments/spiral-model/predict", json={"inputs": [0.1, 0.2]}).json()
    assert pred["prediction"]["label"] in ("red", "green", "blue")
    batch = client.post("/api/deployments/spiral-model/predict", json={"inputs": [[0, 0], [0.5, -0.5]]}).json()
    assert len(batch["predictions"]) == 2

    # taking it offline stops the endpoint and frees the model; deploying again brings it back
    from brick import deploy

    assert client.delete("/api/deployments/spiral-model").json() == {"ok": True}
    assert client.post("/api/deployments/spiral-model/predict", json={"inputs": [0.1, 0.2]}).status_code == 404
    assert r["id"] not in deploy._cache
    client.post("/api/deployments", json={"run_id": r["id"], "name": "Spiral Model"})
    assert client.post("/api/deployments/spiral-model/predict", json={"inputs": [0.1, 0.2]}).status_code == 200

    for fmt in ("pytorch", "torchscript", "onnx", "weights"):
        res = client.get(f"/api/runs/{r['id']}/export/{fmt}")
        assert res.status_code == 200, (fmt, res.text[:300])
        assert len(res.content) > 100

    z = zipfile.ZipFile(io.BytesIO(client.get(f"/api/runs/{r['id']}/export/bundle?name=Spirals").content))
    names = set(z.namelist())
    assert {"model.py", "weights.pt", "serve.py", "preprocess.py", "preprocess.json", "Dockerfile"} <= names

    # the bundle's server works on its own
    with tempfile.TemporaryDirectory() as tmp:
        z.extractall(tmp)
        sys.path.insert(0, tmp)
        try:
            for m in ("serve", "model", "preprocess"):
                sys.modules.pop(m, None)
            import serve  # type: ignore

            c = TestClient(serve.app)
            out = c.post("/predict", json={"inputs": [0.1, 0.2]}).json()
            assert out["prediction"]["label"] == pred["prediction"]["label"]
        finally:
            sys.path.remove(tmp)
            for m in ("serve", "model", "preprocess"):
                sys.modules.pop(m, None)


def test_csv_regression_and_classification():
    import numpy as np

    rng = np.random.default_rng(0)
    n = 400
    a, b = rng.normal(size=n), rng.normal(size=n)
    color = rng.choice(["red", "blue"], n)
    y = 3 * a - 2 * b + (color == "red") * 1.5 + rng.normal(0, 0.1, n)
    rows = ["a,b,color,y"] + [f"{a[i]:.4f},{b[i]:.4f},{color[i]},{y[i]:.4f}" for i in range(n)]
    up = client.post("/api/datasets/upload", files={"file": ("data.csv", "\n".join(rows), "text/csv")}).json()
    assert up["default_target"] == "y" and up["default_task"] == "regression"
    ds = {"id": up["id"], "target": "y", "task": "regression"}
    info = client.post("/api/datasets/describe", json=ds).json()
    assert info["input_shape"] == [4] and info["output_shape"] == [1]

    p = client.post("/api/projects", json={"template": "tabular"}).json()
    g = p["graph"]
    for nd in g["nodes"]:
        if nd["type"] == "Input":
            nd["params"]["shape"] = [4]
    last_linear = [nd for nd in g["nodes"] if nd["type"] == "Linear"][-1]
    last_linear["params"]["out_features"] = 1
    r = client.post("/api/runs", json={"project_id": p["id"], "graph": g, "dataset": ds,
                                       "config": {"epochs": 40, "lr": 0.01}}).json()
    s = wait(r["id"])
    assert s["status"] == "completed", s
    client.post("/api/deployments", json={"run_id": r["id"], "name": "price"})
    out = client.post("/api/deployments/price/predict", json={"inputs": {"a": 1.0, "b": 0.0, "color": "red"}}).json()
    assert abs(out["prediction"]["value"] - 4.5) < 1.0, out

    # wrong output size is caught before training starts
    last_linear["params"]["out_features"] = 3
    res = client.post("/api/runs", json={"project_id": p["id"], "graph": g, "dataset": ds})
    assert res.status_code == 400 and "output" in res.json()["detail"].lower()


def test_tiny_gpt_trains_generates_and_exports():
    p = client.post("/api/projects", json={"template": "gpt"}).json()
    ds = p["dataset"]
    a = client.post("/api/analyze", json={"graph": p["graph"], "dataset": ds}).json()
    assert a["ok"], a

    # a non-causal attention block or a too-small vocabulary is caught before training
    g = {**p["graph"], "nodes": [dict(n, params=dict(n["params"])) for n in p["graph"]["nodes"]]}
    block = next(n for n in g["nodes"] if n["type"] == "TransformerBlock")
    block["params"]["causal"] = False
    emb = next(n for n in g["nodes"] if n["type"] == "Embedding")
    emb["params"]["num_embeddings"] = 10
    bad = client.post("/api/analyze", json={"graph": g, "dataset": ds}).json()
    assert not bad["ok"]
    assert "Causal" in bad["nodes"][block["id"]]["error"] and "Vocabulary" in bad["nodes"][emb["id"]]["error"]
    assert client.post("/api/runs", json={"project_id": p["id"], "graph": g, "dataset": ds}).status_code == 400

    r = client.post("/api/runs", json={"project_id": p["id"], "config": {"epochs": 2, "data_fraction": 0.25}}).json()
    s = wait(r["id"], timeout=300)
    assert s["status"] == "completed", s
    assert s["best"]["val_ppl"] < 12, s["best"]  # random guessing would be ~51
    samples = s["insights"]["samples"]
    assert samples[0]["epoch"] == 0 and samples[-1]["best"] and len(samples[-1]["text"]) == 240

    client.post("/api/deployments", json={"run_id": r["id"], "name": "storyteller"})
    out = client.post("/api/deployments/storyteller/predict",
                      json={"inputs": {"prompt": "Once upon a time", "max_new_tokens": 50}}).json()
    pred = out["prediction"]
    assert pred["text"].startswith("Once upon a time") and len(pred["completion"]) == 50
    batch = client.post("/api/deployments/storyteller/predict", json={"inputs": ["One day", "Mia"]}).json()
    assert len(batch["predictions"]) == 2

    for fmt in ("pytorch", "torchscript", "onnx"):
        res = client.get(f"/api/runs/{r['id']}/export/{fmt}")
        assert res.status_code == 200, (fmt, res.text[:300])

    z = zipfile.ZipFile(io.BytesIO(client.get(f"/api/runs/{r['id']}/export/bundle?name=Stories").content))
    with tempfile.TemporaryDirectory() as tmp:
        z.extractall(tmp)
        sys.path.insert(0, tmp)
        try:
            for m in ("serve", "model", "preprocess"):
                sys.modules.pop(m, None)
            import serve  # type: ignore

            c = TestClient(serve.app)
            res = c.post("/predict", json={"inputs": {"prompt": "Once", "max_new_tokens": 30, "temperature": 0}}).json()
            assert res["prediction"]["text"].startswith("Once") and len(res["prediction"]["completion"]) == 30
        finally:
            sys.path.remove(tmp)
            for m in ("serve", "model", "preprocess"):
                sys.modules.pop(m, None)


def test_text_upload():
    words = "the quick brown fox jumps over the lazy dog and runs into the woods to find a friend. "
    up = client.post("/api/datasets/upload", files={"file": ("book.txt", words * 60, "text/plain")}).json()
    assert up["id"].startswith("text:")
    info = client.post("/api/datasets/describe", json={"id": up["id"], "context": 32}).json()
    assert info["task"] == "next_token" and info["input_shape"] == [32] and info["output_shape"] == [32, info["vocab_size"]]
    short = client.post("/api/datasets/upload", files={"file": ("tiny.txt", "too short", "text/plain")})
    assert short.status_code == 400
