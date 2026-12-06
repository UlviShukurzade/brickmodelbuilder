"""Custom activation: a formula in x (and the learned numbers a and b), read safely."""

import copy
import math
import os
import re
import tempfile

os.environ.setdefault("BRICK_DATA", tempfile.mkdtemp(prefix="brick-test-"))

import pytest  # noqa: E402
import torch  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from brick import formula as F  # noqa: E402
from brick.codegen import generate_code  # noqa: E402
from brick.graph import compile_graph  # noqa: E402
from brick.server import app  # noqa: E402
from brick.templates import get_template  # noqa: E402

client = TestClient(app)

CASES = [  # formula, the same thing in plain Python (x, a, b are floats)
    ("x * sigmoid(x)", lambda x, a, b: x / (1 + math.exp(-x))),
    ("max(x, a*x)", lambda x, a, b: max(x, a * x)),
    ("-x^2 + 3", lambda x, a, b: -(x ** 2) + 3),
    ("2^-x", lambda x, a, b: 2 ** -x),
    ("x - 2 - 1", lambda x, a, b: x - 3),
    ("x / 2 / 4", lambda x, a, b: x / 8),
    ("min(6, max(x, 0))", lambda x, a, b: min(6, max(x, 0))),
    ("log(abs(x) + 1) * b", lambda x, a, b: math.log(abs(x) + 1) * b),
    ("tanh(a*x) + 0.5*sin(pi*x)", lambda x, a, b: math.tanh(a * x) + 0.5 * math.sin(math.pi * x)),
    ("softplus(x) - e", lambda x, a, b: math.log1p(math.exp(x)) - math.e),
]


@pytest.mark.parametrize("text,ref", CASES)
def test_formulas_compute_and_export_the_same_math(text, ref):
    tree = F.parse(text)
    xs = torch.linspace(-3, 3, 13, dtype=torch.float64)
    a, b = torch.tensor(0.3, dtype=torch.float64), torch.tensor(1.7, dtype=torch.float64)
    got = F.evaluate(tree, {"x": xs, "a": a, "b": b})
    want = torch.tensor([ref(float(x), 0.3, 1.7) for x in xs], dtype=torch.float64)
    assert torch.allclose(got, want, atol=1e-9)
    # the exported code is written from the same tree, so it computes the same numbers
    code = F.code(tree, {"x": "x", "a": "a", "b": "b"})
    out = eval(code, {"torch": torch, "nn": torch.nn, "x": xs, "a": a, "b": b})  # our own generated code, not user text
    assert torch.allclose(out, want, atol=1e-9)


@pytest.mark.parametrize("text,says", [
    ("", "Type a formula"),
    ("2x", "Write * between"),
    ("x +", "ends too early"),
    ("foo(x)", "isn't a function"),
    ("y * 2", "means nothing here"),
    ("__import__('os').system('ls')", "I can't read"),
    ("x.real", "I can't read"),
    ("(x", "Expected ')'"),
    ("max(x)", "Expected ','"),
])
def test_anything_else_is_refused_with_a_plain_message(text, says):
    with pytest.raises(F.FormulaError, match=re.escape(says)):
        F.parse(text)


@pytest.mark.parametrize("text,says", [("log(x)", "gives no number"), ("1/x", "gives no number"),
                                        ("sqrt(abs(x))", "infinitely steep"), ("exp(x)^100", "gives no number")])
def test_formulas_that_would_break_learning_are_refused(text, says):
    with pytest.raises(F.FormulaError, match=says):
        F.check(F.parse(text))


def graph_with(formula: str, a: float = 0.1):
    t = get_template("spirals")
    g = copy.deepcopy(t["graph"])
    relu = next(n for n in g["nodes"] if n["type"] == "ReLU")
    relu["type"] = "Formula"
    relu["params"] = {"formula": formula, "a": a, "b": 1.0}
    return t, g, relu["id"]


def test_the_brick_learns_a_and_shows_its_curve():
    t, g, fid = graph_with("max(x, a*x)", a=0.1)
    res = client.post("/api/analyze", json={"graph": g, "dataset": t["dataset"]}).json()
    assert res["ok"] and res["nodes"][fid]["params"] == 1  # a is one learned number

    bad = copy.deepcopy(g)
    next(n for n in bad["nodes"] if n["id"] == fid)["params"]["formula"] = "x * y"
    res = client.post("/api/analyze", json={"graph": bad, "dataset": t["dataset"]}).json()
    assert not res["ok"] and "means nothing here" in res["nodes"][fid]["error"]

    live = lambda steps: client.post("/api/live", json={"session": "fx", "graph": g, "dataset": t["dataset"],  # noqa: E731
                                                       "config": {**t["training"], "lr": 0.05}, "steps": steps}).json()
    start = live(0)["nodes"][fid]["curve"]
    assert start["learned"] == {"a": 0.1} and len(start["y"]) == len(start["slope"]) and start["inputs"]
    assert abs(start["slope"][0] - 0.1) < 1e-4 and abs(start["slope"][-1] - 1) < 1e-4  # leaky: 0.1 on the left, 1 on the right
    for _ in range(4):
        r = live(40)
    assert r["nodes"][fid]["curve"]["learned"]["a"] != 0.1  # the model moved a

    # exported code: the formula written out, a and b as learned weights
    gm, _, _ = compile_graph(g, (2,), "float", device="cpu")
    code = generate_code(g, (2,), "float", with_example=False)
    assert "torch.maximum(" in code and ".a * " in code
    env: dict = {}
    exec(code, env)
    m = env["BrickModel"]()
    m.load_state_dict(gm.state_dict())
    x = torch.randn(7, 2)
    assert torch.allclose(m(x), gm(x))
