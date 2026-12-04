"""One learning step, slowly: the backward pass on one example."""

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


def bp(session, graph, dataset, **kw):
    r = client.post("/api/backprop", json={"session": session, "graph": graph, "dataset": dataset, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def values(viz):
    return np.frombuffer(base64.b64decode(viz["data"]), dtype=np.int8)[: viz["shown"]].astype(float) / 127 * viz["scale"]


def test_the_way_back_on_spirals():
    t = get_template("spirals")
    g, ds, cfg = t["graph"], t["dataset"], t["training"]
    r = bp("bp1", g, ds, config=cfg, index=5, lr=0.03)
    assert r["can"]
    ids = [n["id"] for n in g["nodes"]]
    # from the last brick back to the Input, every brick on the way
    assert r["order"] == list(reversed(ids[1:-1])) + [ids[0]]
    a = r["answer"]
    assert a["kind"] == "classes" and abs(sum(a["probs"]) - 1) < 1e-3
    # the push on the answer is "right answer minus what it said", and the last Linear gets exactly that
    want = np.eye(3)[a["right"]] - np.array(a["probs"])
    assert np.allclose(a["push"], want, atol=1e-3)
    assert np.allclose(values(r["nodes"][ids[-2]]["push"]), want, atol=0.02)
    assert all(r["nodes"][i]["blame"] > 0 for i in r["order"])
    relus = [n["id"] for n in g["nodes"] if n["type"] == "ReLU"]
    assert all(0 <= r["nodes"][i]["off"] <= 1 for i in relus)
    linears = [n["id"] for n in g["nodes"] if n["type"] == "Linear"]
    assert all(r["nodes"][i]["weights"]["relative"] > 0 and r["nodes"][i]["weights"]["viz"]["kind"] == "grid" for i in linears)
    assert r["nodes"][ids[0]]["input_push"]["names"] == ["x", "y"]
    assert not r["applied"]

    # looking changes nothing; taking the step makes this example's right answer more likely
    again = bp("bp1", g, ds, config=cfg, index=5, lr=0.03)
    assert again["answer"]["probs"] == a["probs"]
    step = bp("bp1", g, ds, config=cfg, index=5, lr=0.1, apply=True)
    assert step["applied"] and step["right_after"] > step["right_before"]
    assert step["preview"]["live"]["step"] == 1 and step["preview"]["index"] == 5


def test_text_models_and_what_cant_learn():
    t = get_template("gpt")
    g, ds, cfg = t["graph"], t["dataset"], t["training"]
    r = bp("bp2", g, ds, config=cfg, index=0)
    assert r["can"] and r["answer"]["kind"] == "next"
    emb = next(n["id"] for n in g["nodes"] if n["type"] == "Embedding")
    assert 0 < r["nodes"][emb]["weights"]["rows"] < 64  # only the tokens in this example change
    assert all("input_push" not in v for v in r["nodes"].values())  # token ids can't be nudged
    step = bp("bp2", g, ds, config=cfg, index=0, lr=0.1, apply=True)
    assert step["right_after"] > step["right_before"]

    # an Output that doesn't fit the data: nothing to learn from yet
    bad = copy.deepcopy(get_template("spirals"))
    for n in bad["graph"]["nodes"]:
        if n["type"] == "Linear" and n["params"]["out_features"] == 3:
            n["params"]["out_features"] = 4
    r = bp("bp3", bad["graph"], bad["dataset"], config=bad["training"])
    assert r["can"] is False and "Linear" in r["reason"]
