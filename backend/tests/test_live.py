"""Watch it learn: training in the editor, a few steps per request."""

import base64
import copy
import os
import tempfile

os.environ.setdefault("BRICK_DATA", tempfile.mkdtemp(prefix="brick-test-"))

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from brick.server import app  # noqa: E402
from brick.templates import get_template  # noqa: E402

client = TestClient(app)


def live(session, graph, dataset, **kw):
    r = client.post("/api/live", json={"session": session, "graph": graph, "dataset": dataset, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def node_id(graph, typ, nth=0):
    return [n["id"] for n in graph["nodes"] if n["type"] == typ][nth]


def maps(viz):
    return np.frombuffer(base64.b64decode(viz["data"]), dtype=np.int8).reshape(viz["shown"], viz["h"], viz["w"])


def test_spirals_learn_and_every_brick_changes():
    t = get_template("spirals")
    g, ds, cfg = t["graph"], t["dataset"], t["training"]
    start = live("s1", g, ds, config=cfg)
    assert start["live"]["step"] == 0 and start["live"]["can_learn"]
    acc0 = start["live"]["history"][-1]["acc"]
    for _ in range(12):
        r = live("s1", g, ds, config=cfg, steps=50)
    assert r["live"]["step"] == 600 and len(r["live"]["history"]) == 13
    assert r["live"]["history"][-1]["acc"] > 0.9 > acc0  # it really learned
    first = node_id(g, "Linear")
    assert not np.array_equal(maps(start["nodes"][first]["plane"]), maps(r["nodes"][first]["plane"]))

    # just looking (steps=0) keeps the learned weights: another example, same model
    look = live("s1", g, ds, config=cfg, index=3)
    assert look["live"]["step"] == 600 and look["index"] == 3
    out = look["nodes"][node_id(g, "Output")]["prediction"]
    assert out["probs"][out["target"]] > 0.5

    # a different seed starts over from random weights
    again = live("s1", g, ds, config=cfg, seed=1)
    assert again["live"]["step"] == 0


def test_plane_maps_cover_the_whole_plane():
    t = get_template("spirals")
    r = live("s2", t["graph"], t["dataset"], config=t["training"])
    plane = r["plane"]
    assert plane["res"] == 32 and len(plane["points"]) == 300 and plane["labels"] == ["red", "green", "blue"]
    cls = np.frombuffer(base64.b64decode(plane["decision"]["cls"]), dtype=np.uint8)
    assert cls.size == 32 * 32 and cls.max() <= 2
    relu = r["nodes"][node_id(t["graph"], "ReLU")]["plane"]
    assert relu["count"] == 64 and relu["shown"] == 16
    assert maps(relu).min() >= 0  # ReLU never goes below zero anywhere on the plane
    # images and text have no plane
    assert live("s3", get_template("gpt")["graph"], get_template("gpt")["dataset"])["plane"] is None


def test_editing_the_model_starts_learning_over_but_moving_a_brick_does_not():
    t = get_template("spirals")
    g, ds, cfg = copy.deepcopy(t["graph"]), t["dataset"], t["training"]
    live("s4", g, ds, config=cfg, steps=20)
    for n in g["nodes"]:
        n["position"]["x"] += 100
    assert live("s4", g, ds, config=cfg)["live"]["step"] == 20
    next(n for n in g["nodes"] if n["type"] == "Linear")["params"]["out_features"] = 32
    assert live("s4", g, ds, config=cfg)["live"]["step"] == 0


def test_a_broken_model_says_why_it_cannot_learn():
    t = get_template("spirals")
    g = copy.deepcopy(t["graph"])
    [n for n in g["nodes"] if n["type"] == "Linear"][-1]["params"]["out_features"] = 5
    r = live("s5", g, t["dataset"], steps=10)
    assert not r["live"]["can_learn"] and "output" in r["live"]["reason"].lower()
    assert r["live"]["step"] == 0
    assert r["nodes"][node_id(g, "Linear")]["viz"]  # the random-weight preview still works


def test_text_model_learns_live():
    t = get_template("gpt")
    r = live("s6", t["graph"], t["dataset"], config=t["training"])
    loss0 = r["live"]["history"][-1]["loss"]
    for _ in range(4):
        r = live("s6", t["graph"], t["dataset"], config=t["training"], steps=10)
    assert r["live"]["step"] > 0 and r["live"]["history"][-1]["loss"] < loss0
    assert r["nodes"][node_id(t["graph"], "TransformerBlock")]["attention"]


# ---------------------------------------------------------------- what it learned, why, where it's wrong, races
def _stripes_dataset():
    """A tiny uploaded image dataset: vertical vs horizontal stripes, 16×16."""
    import io
    import zipfile

    from PIL import Image

    rng = np.random.default_rng(0)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for cls in ("vertical", "horizontal"):
            for i in range(30):
                a = np.zeros((16, 16), np.uint8)
                k = rng.integers(0, 4)
                if cls == "vertical":
                    a[:, k::4] = 255
                else:
                    a[k::4, :] = 255
                a = np.clip(a.astype(int) + rng.integers(-40, 40, a.shape), 0, 255).astype(np.uint8)
                png = io.BytesIO()
                Image.fromarray(a).convert("RGB").save(png, "PNG")
                z.writestr(f"stripes/{cls}/{i}.png", png.getvalue())
    up = client.post("/api/datasets/upload", files={"file": ("stripes.zip", buf.getvalue(), "application/zip")})
    assert up.status_code == 200, up.text
    return {"id": up.json()["id"], "image_size": 16}


def _chain(*bricks):
    nodes = [{"id": "in", "type": "Input", "params": {"shape": [3, 16, 16], "dtype": "float"}, "position": {"x": 0, "y": 0}}]
    for i, (typ, params) in enumerate(bricks):
        nodes.append({"id": f"b{i}", "type": typ, "params": params, "position": {"x": 0, "y": 100 * (i + 1)}})
    nodes.append({"id": "out", "type": "Output", "params": {}, "position": {"x": 0, "y": 100 * (len(bricks) + 1)}})
    edges = [{"source": a["id"], "target": b["id"]} for a, b in zip(nodes, nodes[1:])]
    return {"nodes": nodes, "edges": edges}


def test_bricks_show_what_they_learned():
    ds = _stripes_dataset()
    cnn = _chain(("Conv2d", {"out_channels": 4, "kernel_size": 3, "stride": 1, "padding": "same"}), ("ReLU", {}),
                 ("Conv2d", {"out_channels": 4, "kernel_size": 3, "stride": 1, "padding": "same"}), ("Flatten", {}),
                 ("Linear", {"out_features": 2, "bias": True}))
    r = live("l1", cnn, ds)
    f = r["nodes"]["b0"]["learned"]
    assert f["kind"] == "filters" and f["channels"] == 3 and f["shown"] == 4 and (f["h"], f["w"]) == (3, 3)
    assert r["nodes"]["b2"]["learned"]["kind"] == "deep_filters"  # deeper filters aren't drawn as pictures
    before = f["data"]
    r = live("l1", cnn, ds, steps=20)
    assert r["nodes"]["b0"]["learned"]["data"] != before  # the filters change as it learns

    mlp = _chain(("Flatten", {}), ("Linear", {"out_features": 6, "bias": True}), ("ReLU", {}), ("Linear", {"out_features": 2, "bias": True}))
    w = live("l2", mlp, ds)["nodes"]["b1"]["learned"]
    assert w["kind"] == "filters" and (w["h"], w["w"]) == (16, 16) and w["shown"] == 6  # one weight per pixel

    gpt = get_template("gpt")
    emb = live("l3", gpt["graph"], gpt["dataset"])["nodes"][node_id(gpt["graph"], "Embedding")]["learned"]
    assert emb["kind"] == "embedding" and len(emb["points"]) == len(emb["tokens"]) > 20


def test_why_this_guess():
    ds = _stripes_dataset()
    mlp = _chain(("Flatten", {}), ("Linear", {"out_features": 16, "bias": True}), ("ReLU", {}), ("Linear", {"out_features": 2, "bias": True}))
    for _ in range(10):
        r = live("w1", mlp, ds, steps=20)
    why = r["nodes"]["out"]["why"]
    assert why["kind"] == "pixels" and (why["h"], why["w"]) == (16, 16)
    assert why["target"] in ("vertical", "horizontal")

    gpt = get_template("gpt")
    r = live("w2", gpt["graph"], gpt["dataset"], text="Once upon a ti")
    why = r["nodes"][node_id(gpt["graph"], "Output")]["why"]
    assert why["kind"] == "tokens" and len(why["values"]) == len("Once upon a ti") and max(map(abs, why["values"])) == 1

    sp = get_template("spirals")
    why = live("w3", sp["graph"], sp["dataset"])["nodes"][node_id(sp["graph"], "Output")]["why"]
    assert why["kind"] == "fields" and why["names"] == ["x", "y"]


def test_where_it_is_wrong():
    t = get_template("spirals")
    m0 = live("m1", t["graph"], t["dataset"], config=t["training"])["live"]["mistakes"]
    assert m0["kind"] == "wrong" and m0["count"] > 100 and len(m0["items"]) == 12
    for _ in range(8):
        r = live("m1", t["graph"], t["dataset"], config=t["training"], steps=50)
    m = r["live"]["mistakes"]
    assert m["count"] < m0["count"] / 3
    sure = [it["sure"] for it in m["items"]]
    assert sure == sorted(sure, reverse=True)  # most confident mistakes first
    it = m["items"][0]
    shown = live("m1", t["graph"], t["dataset"], config=t["training"], index=it["index"])  # follow it through the bricks
    pred = shown["nodes"][node_id(t["graph"], "Output")]["prediction"]
    assert pred["labels"][pred["target"]] == it["answer"]

    f = get_template("forecast")
    misses = live("m2", f["graph"], f["dataset"], config=f["training"], steps=5)["live"]["mistakes"]
    assert misses["kind"] == "misses" and misses["items"][0]["off"] >= misses["items"][-1]["off"]


def test_race_two_versions():
    t = get_template("spirals")
    a = t["graph"]
    b = copy.deepcopy(a)
    for rid in [n["id"] for n in b["nodes"] if n["type"] == "ReLU"]:  # B: no ReLU, so only straight lines
        src = next(e["source"] for e in b["edges"] if e["target"] == rid)
        dst = next(e["target"] for e in b["edges"] if e["source"] == rid)
        b["edges"] = [e for e in b["edges"] if rid not in (e["source"], e["target"])] + [{"source": src, "target": dst}]
        b["nodes"] = [n for n in b["nodes"] if n["id"] != rid]
    for _ in range(8):
        r = live("r1", b, t["dataset"], config=t["training"], steps=50, race=a)
    assert r["live"]["step"] == r["race"]["live"]["step"] == 400
    assert r["race"]["live"]["history"][-1]["acc"] > 0.9 > 0.6 > r["live"]["history"][-1]["acc"]
    assert r["race"]["plane"] and r["race"]["prediction"]["kind"] == "probs"

    for _ in range(2):  # the same model learns the same way: same start, same batches
        r = live("r2", a, t["dataset"], config=t["training"], steps=30, race=a)
    assert r["live"]["history"][-1] == r["race"]["live"]["history"][-1]

    c = copy.deepcopy(a)  # changing B starts both over, so the race stays fair
    next(n for n in c["nodes"] if n["type"] == "Linear")["params"]["out_features"] = 8
    r = live("r2", c, t["dataset"], config=t["training"], steps=10, race=a)
    assert r["live"]["step"] == r["race"]["live"]["step"] == 10


def test_going_back_to_a_keeps_what_a_learned():
    t = get_template("spirals")
    a = t["graph"]
    b = copy.deepcopy(a)
    next(n for n in b["nodes"] if n["type"] == "Linear")["params"]["out_features"] = 8
    for _ in range(3):
        live("r3", b, t["dataset"], config=t["training"], steps=20, race=a)
    back = live("r3", a, t["dataset"], config=t["training"])  # race stopped, A back in the editor
    assert back["live"]["step"] == 60
