"""Live preview: one example through the untrained model, brick by brick."""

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


def preview(graph, dataset, **kw):
    r = client.post("/api/preview", json={"graph": graph, "dataset": dataset, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def values(viz):
    q = np.frombuffer(base64.b64decode(viz["data"]), dtype=np.int8).astype(np.float32)
    return q / 127 * viz["scale"]


def node_id(graph, typ, nth=0):
    return [n["id"] for n in graph["nodes"] if n["type"] == typ][nth]


def test_every_brick_gets_a_picture_and_the_output_a_guess():
    for tid in ("spirals", "gpt", "forecast"):
        t = get_template(tid)
        r = preview(t["graph"], t["dataset"])
        assert r["ok"] and r["count"] > 0
        for n in t["graph"]["nodes"]:
            entry = r["nodes"][n["id"]]
            if n["type"] == "Output":
                assert entry["prediction"]["kind"] in ("probs", "next", "value"), tid
            else:
                assert entry["viz"]["kind"] in ("maps", "grid", "vector", "series", "tokens"), (tid, n["type"])
                assert entry["shape"]
    spirals = get_template("spirals")
    r = preview(spirals["graph"], spirals["dataset"])
    out = r["nodes"][node_id(spirals["graph"], "Output")]["prediction"]
    assert abs(sum(out["probs"]) - 1) < 1e-3 and out["labels"] == ["red", "green", "blue"]
    assert r["example"]["kind"] == "point" and r["example"]["label"] in out["labels"]
    relu = r["nodes"][node_id(spirals["graph"], "ReLU")]
    assert relu["stats"]["min"] >= 0 and relu["stats"]["zeros"] > 0.1  # ReLU really zeroes the negatives


def test_editing_one_brick_keeps_the_others_random_weights():
    t = get_template("spirals")
    first, second = node_id(t["graph"], "Linear", 0), node_id(t["graph"], "Linear", 1)
    a = preview(t["graph"], t["dataset"])
    g = copy.deepcopy(t["graph"])
    for n in g["nodes"]:
        if n["id"] == second:
            n["params"]["out_features"] = 32
    b = preview(g, t["dataset"])
    assert np.array_equal(values(a["nodes"][first]["viz"]), values(b["nodes"][first]["viz"]))
    assert b["nodes"][second]["shape"] == [32]
    c = preview(t["graph"], t["dataset"], seed=1)  # re-rolled weights differ
    assert not np.array_equal(values(a["nodes"][first]["viz"]), values(c["nodes"][first]["viz"]))
    d = preview(t["graph"], t["dataset"], index=5)  # another example differs too
    assert d["index"] == 5 and d["example"] != a["example"]


def test_attention_is_captured_and_causal_hides_the_future():
    t = get_template("gpt")
    block = node_id(t["graph"], "TransformerBlock")
    att = preview(t["graph"], t["dataset"])["nodes"][block]["attention"]
    T, H = att["size"], att["heads"]
    w = np.frombuffer(base64.b64decode(att["data"]), dtype=np.uint8).reshape(H, T, T) / 255
    assert H == 4 and T == 64
    assert np.all(np.triu(w, 1) == 0)  # nobody looks ahead
    assert np.allclose(w.sum(-1), 1, atol=0.05)
    g = copy.deepcopy(t["graph"])
    for n in g["nodes"]:
        if n["type"] == "TransformerBlock":
            n["params"]["causal"] = False
    att = preview(g, t["dataset"])["nodes"][block]["attention"]
    w = np.frombuffer(base64.b64decode(att["data"]), dtype=np.uint8).reshape(H, T, T) / 255
    assert np.triu(w, 1).sum() > 1  # without the mask, positions see the future


def test_typed_text_is_trimmed_to_what_was_typed():
    t = get_template("gpt")
    r = preview(t["graph"], t["dataset"], text="Once upon a time")
    assert r["typed"] and r["example"]["text"] == "Once upon a time" and r["prompt"]
    inp = r["nodes"][node_id(t["graph"], "Input")]["viz"]
    assert "".join(inp["tokens"]) == "Once upon a time"
    assert r["nodes"][node_id(t["graph"], "Embedding")]["viz"]["rows"] == 16
    pred = r["nodes"][node_id(t["graph"], "Output")]["prediction"]
    assert len(pred["guesses"]) == 16 and pred["target"] == "nce upon a time"


def test_broken_graph_still_previews_up_to_the_problem():
    t = get_template("spirals")
    g = copy.deepcopy(t["graph"])
    g["nodes"].append({"id": "bad", "type": "Conv2d", "params": {}, "position": {"x": 0, "y": 150}})
    lin = node_id(g, "Linear", 1)
    g["edges"] = [e for e in g["edges"] if e["target"] != lin] + [
        {"source": node_id(g, "ReLU", 0), "target": "bad"}, {"source": "bad", "target": lin}]
    r = preview(g, t["dataset"])
    assert not r["ok"]
    assert r["nodes"][node_id(g, "Linear", 0)]["viz"]  # before the broken brick: still shown
    assert "bad" not in r["nodes"] and lin not in r["nodes"]


def test_missing_download_is_reported_not_fetched():
    t = get_template("mnist")
    r = preview(t["graph"], t["dataset"])
    assert r["needs_download"] and "MNIST" in r["message"]
