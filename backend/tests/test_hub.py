"""Models from Hugging Face, opened as bricks. Tiny made-up models with the same layout and names
as the real ones (so nothing is downloaded), checked against plain reference code."""

import math
import os
import tempfile

os.environ.setdefault("BRICK_DATA", tempfile.mkdtemp(prefix="brick-test-"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from brick import datasets, hub, preview  # noqa: E402
from brick.codegen import generate_code  # noqa: E402
from brick.graph import compile_graph  # noqa: E402
from brick.preprocess import normalize_images  # noqa: E402
from brick.server import app  # noqa: E402

client = TestClient(app)
g = torch.Generator().manual_seed(0)


def rand(*shape, scale=0.2):
    return torch.randn(*shape, generator=g) * scale


def norm(prefix, d, eps_keys=("weight", "bias")):
    return {f"{prefix}.weight": 1 + rand(d, scale=0.1), f"{prefix}.bias": rand(d, scale=0.1)}


def bn(prefix, c):
    return {f"{prefix}.weight": 1 + rand(c, scale=0.1), f"{prefix}.bias": rand(c, scale=0.1),
            f"{prefix}.running_mean": rand(c, scale=0.1), f"{prefix}.running_var": torch.rand(c, generator=g) + 0.5,
            f"{prefix}.num_batches_tracked": torch.tensor(7)}


def open_model(repo, family, config, tensors):
    """What downloading does after the download: convert the weights into bricks."""
    key = hub.key_for(repo)
    hub._dir(key).mkdir(parents=True, exist_ok=True)
    path = hub._dir(key) / "raw.safetensors"
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path))
    hub._convert(repo, key, family, config, path, {}, path.stat().st_size)
    return hub.meta(key)


def build(m, shape=None, dtype=None):
    gm, an, steps = compile_graph(m["graph"], shape, dtype, device="cpu")
    assert gm is not None, an.to_json()
    return gm.eval(), an


# ---------------------------------------------------------------- GPT-2
def test_gpt2_matches_reference():
    d, H, L, V, P = 16, 2, 2, 40, 32
    t = {"wte.weight": rand(V, d), "wpe.weight": rand(P, d), **norm("ln_f", d)}
    for i in range(L):
        p = f"h.{i}."
        t |= {**norm(p + "ln_1", d), **norm(p + "ln_2", d),
              p + "attn.c_attn.weight": rand(d, 3 * d), p + "attn.c_attn.bias": rand(3 * d),
              p + "attn.c_proj.weight": rand(d, d), p + "attn.c_proj.bias": rand(d),
              p + "mlp.c_fc.weight": rand(d, 4 * d), p + "mlp.c_fc.bias": rand(4 * d),
              p + "mlp.c_proj.weight": rand(4 * d, d), p + "mlp.c_proj.bias": rand(d)}
    cfg = {"model_type": "gpt2", "n_embd": d, "n_head": H, "n_layer": L, "n_positions": P, "vocab_size": V,
           "activation_function": "gelu_new"}
    m = open_model("test/tiny-gpt2", "gpt2", cfg, t)
    gm, an = build(m, (12,), "long")
    assert {r.pretrained["state"] for r in an.nodes.values() if r.pretrained} == {"kept"}

    ids = torch.randint(0, V, (3, 12), generator=g)
    T = ids.shape[1]
    x = t["wte.weight"][ids] + t["wpe.weight"][:T]
    for i in range(L):
        p = f"h.{i}."
        h = F.layer_norm(x, (d,), t[p + "ln_1.weight"], t[p + "ln_1.bias"], 1e-5)
        q, k, v = (h @ t[p + "attn.c_attn.weight"] + t[p + "attn.c_attn.bias"]).split(d, -1)
        heads = lambda z: z.view(3, T, H, d // H).transpose(1, 2)  # noqa: E731
        att = heads(q) @ heads(k).transpose(-2, -1) / math.sqrt(d // H)
        att = att.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf")).softmax(-1)
        y = (att @ heads(v)).transpose(1, 2).reshape(3, T, d)
        x = x + y @ t[p + "attn.c_proj.weight"] + t[p + "attn.c_proj.bias"]
        h = F.layer_norm(x, (d,), t[p + "ln_2.weight"], t[p + "ln_2.bias"], 1e-5)
        x = x + F.gelu(h @ t[p + "mlp.c_fc.weight"] + t[p + "mlp.c_fc.bias"], approximate="tanh") @ t[p + "mlp.c_proj.weight"] \
            + t[p + "mlp.c_proj.bias"]
    want = F.layer_norm(x, (d,), t["ln_f.weight"], t["ln_f.bias"], 1e-5) @ t["wte.weight"].T
    with torch.no_grad():
        assert torch.allclose(gm(ids), want, atol=1e-4)

    # the exported PyTorch code is the same model: same answers with the same numbers
    env: dict = {}
    exec(generate_code(m["graph"], (12,), "long", with_example=False), env)
    exported = env["BrickModel"]().eval()
    exported.load_state_dict(gm.state_dict())
    with torch.no_grad():
        assert torch.allclose(exported(ids), want, atol=1e-4)


# ---------------------------------------------------------------- DistilBERT
def test_distilbert_matches_reference():
    d, H, L, V, P, FF = 16, 2, 2, 40, 32, 32
    e = "distilbert.embeddings."
    t = {e + "word_embeddings.weight": rand(V, d), e + "position_embeddings.weight": rand(P, d),
         **norm(e + "LayerNorm", d), "pre_classifier.weight": rand(d, d), "pre_classifier.bias": rand(d),
         "classifier.weight": rand(2, d), "classifier.bias": rand(2)}
    for i in range(L):
        p = f"distilbert.transformer.layer.{i}."
        for lin in ("q_lin", "k_lin", "v_lin", "out_lin"):
            t |= {p + f"attention.{lin}.weight": rand(d, d), p + f"attention.{lin}.bias": rand(d)}
        t |= {p + "ffn.lin1.weight": rand(FF, d), p + "ffn.lin1.bias": rand(FF), p + "ffn.lin2.weight": rand(d, FF),
              p + "ffn.lin2.bias": rand(d), **norm(p + "sa_layer_norm", d), **norm(p + "output_layer_norm", d)}
    cfg = {"model_type": "distilbert", "dim": d, "n_heads": H, "n_layers": L, "hidden_dim": FF, "vocab_size": V,
           "max_position_embeddings": P, "activation": "gelu", "id2label": {"0": "NEGATIVE", "1": "POSITIVE"}}
    m = open_model("test/tiny-distilbert", "distilbert", cfg, t)
    assert m["labels"] == ["NEGATIVE", "POSITIVE"]
    gm, an = build(m, (10,), "long")

    ids = torch.randint(0, V, (3, 10), generator=g)
    T = ids.shape[1]
    ln = lambda z, name: F.layer_norm(z, (d,), t[name + ".weight"], t[name + ".bias"], 1e-12)  # noqa: E731
    lin = lambda z, name: z @ t[name + ".weight"].T + t[name + ".bias"]  # noqa: E731
    x = ln(t[e + "word_embeddings.weight"][ids] + t[e + "position_embeddings.weight"][:T], e + "LayerNorm")
    for i in range(L):
        p = f"distilbert.transformer.layer.{i}."
        heads = lambda z: z.view(3, T, H, d // H).transpose(1, 2)  # noqa: E731
        q, k, v = (heads(lin(x, p + f"attention.{n}")) for n in ("q_lin", "k_lin", "v_lin"))
        y = ((q @ k.transpose(-2, -1) / math.sqrt(d // H)).softmax(-1) @ v).transpose(1, 2).reshape(3, T, d)
        x = ln(x + lin(y, p + "attention.out_lin"), p + "sa_layer_norm")
        x = ln(x + lin(F.gelu(lin(x, p + "ffn.lin1")), p + "ffn.lin2"), p + "output_layer_norm")
    want = lin(F.relu(lin(x[:, 0], "pre_classifier")), "classifier")
    with torch.no_grad():  # Layer Norm's tiny safety number differs (1e-5 in Brick, 1e-12 in DistilBERT)
        assert torch.allclose(gm(ids), want, atol=1e-3)


# ---------------------------------------------------------------- ResNet
def resnet_weights():
    r = "resnet."
    t = {r + "embedder.embedder.convolution.weight": rand(8, 3, 7, 7), **bn(r + "embedder.embedder.normalization", 8)}
    s0 = r + "encoder.stages.0.layers.0."
    s1 = r + "encoder.stages.1.layers.0."
    t |= {s0 + "layer.0.convolution.weight": rand(8, 8, 3, 3), **bn(s0 + "layer.0.normalization", 8),
          s0 + "layer.1.convolution.weight": rand(8, 8, 3, 3), **bn(s0 + "layer.1.normalization", 8),
          s1 + "shortcut.convolution.weight": rand(16, 8, 1, 1), **bn(s1 + "shortcut.normalization", 16),
          s1 + "layer.0.convolution.weight": rand(16, 8, 3, 3), **bn(s1 + "layer.0.normalization", 16),
          s1 + "layer.1.convolution.weight": rand(16, 16, 3, 3), **bn(s1 + "layer.1.normalization", 16),
          "classifier.1.weight": rand(5, 16), "classifier.1.bias": rand(5)}
    cfg = {"model_type": "resnet", "embedding_size": 8, "hidden_sizes": [8, 16], "depths": [1, 1], "layer_type": "basic",
           "downsample_in_first_stage": False, "id2label": {str(i): f"thing {i}, other name" for i in range(5)}}
    return cfg, t


def test_resnet_matches_reference_and_resizing_starts_one_brick_fresh():
    cfg, t = resnet_weights()
    m = open_model("test/tiny-resnet", "resnet", cfg, t)
    assert m["labels"][0] == "thing 0"  # only the first of the synonyms
    gm, an = build(m, (3, 64, 64), "float")

    def cbn(x, p, stride, k, relu):
        x = F.conv2d(x, t[p + ".convolution.weight"], stride=stride, padding=k // 2)
        x = F.batch_norm(x, t[p + ".normalization.running_mean"], t[p + ".normalization.running_var"],
                         t[p + ".normalization.weight"], t[p + ".normalization.bias"], False, 0.0, 1e-5)
        return F.relu(x) if relu else x

    x = torch.randn(2, 3, 64, 64, generator=g)
    s0, s1 = "resnet.encoder.stages.0.layers.0", "resnet.encoder.stages.1.layers.0"
    h = F.max_pool2d(cbn(x, "resnet.embedder.embedder", 2, 7, True), 3, 2, 1)
    h = F.relu(h + cbn(cbn(h, s0 + ".layer.0", 1, 3, True), s0 + ".layer.1", 1, 3, False))
    h = F.relu(cbn(h, s1 + ".shortcut", 2, 1, False) + cbn(cbn(h, s1 + ".layer.0", 2, 3, True), s1 + ".layer.1", 1, 3, False))
    want = h.mean((2, 3)) @ t["classifier.1.weight"].T + t["classifier.1.bias"]
    with torch.no_grad():
        assert torch.allclose(gm(x), want, atol=1e-4)

    # its own answers until the last brick is resized: then only that brick starts fresh
    assert hub.own_labels(m["graph"], 5)[0][1] == "thing 1"
    graph = {**m["graph"], "nodes": [{**n, "params": {**n["params"], "out_features": 3}} if n["id"] == "classifier" else n
                                     for n in m["graph"]["nodes"]]}
    _, an, steps = compile_graph(graph, (3, 64, 64), "float", device="cpu", seed=0)
    states = {nid: r.pretrained["state"] for nid, r in an.nodes.items() if r.pretrained}
    assert states.pop("classifier") == "resized" and set(states.values()) == {"kept"}
    assert hub.own_labels(graph, 3) is None
    conv = next(s for s in steps if s.node_id == "stem-conv")
    assert torch.equal(conv.module.weight, t["resnet.embedder.embedder.convolution.weight"])

    # the editor's view of the same thing, and a project that starts from it
    res = client.post("/api/analyze", json={"graph": graph}).json()
    assert res["nodes"]["classifier"]["pretrained"]["state"] == "resized"
    p = client.post("/api/projects/from-model", json={"model": m["key"]}).json()
    assert p["name"] == "tiny-resnet" and any(n.get("pretrained") == m["key"] for n in p["graph"]["nodes"])
    listed = {x["key"]: x["state"] for x in client.get("/api/models").json()}
    assert listed[m["key"]] == "ready" and listed["openai-community--gpt2"] in ("none", "ready")


def test_bad_model_names_are_refused():
    assert client.post("/api/models", json={"repo": "not a model"}).status_code == 400
    assert client.post("/api/projects/from-model", json={"model": "nobody--nothing"}).status_code == 400


# ---------------------------------------------------------------- data shaped for a downloaded model
def test_small_gray_images_are_scaled_up_into_color():
    spec = {"channels": 3, "size": [16, 16], "mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}
    x = normalize_images(torch.full((2, 1, 4, 4), 255, dtype=torch.uint8), spec)
    assert x.shape == (2, 3, 16, 16) and torch.allclose(x, torch.full_like(x, 2.0))


def test_reviews_dataset_and_a_sentence_model():
    data = datasets.load({"id": "reviews", "context": 96}, log=lambda *a: None)
    assert data.x_train.shape[1] == 96 and set(data.y_train.unique().tolist()) == {0, 1}
    vocab = len(data.spec["vocab"])
    graph = {"nodes": [
        {"id": "i", "type": "Input", "params": {"shape": [96], "dtype": "long"}, "position": {"x": 0, "y": 0}},
        {"id": "e", "type": "Embedding", "params": {"num_embeddings": vocab, "embedding_dim": 8}, "position": {"x": 0, "y": 96}},
        {"id": "p", "type": "SequencePool", "params": {"mode": "first"}, "position": {"x": 0, "y": 192}},
        {"id": "l", "type": "Linear", "params": {"out_features": 2}, "position": {"x": 0, "y": 288}},
        {"id": "o", "type": "Output", "params": {}, "position": {"x": 0, "y": 384}}],
        "edges": [{"source": a, "target": b} for a, b in ("ie", "ep", "pl", "lo")]}
    r = preview.run(graph, {"id": "reviews", "context": 96}, index=3)
    assert r["example"]["kind"] == "sentence" and r["example"]["label"] in ("negative", "positive")
    assert r["nodes"]["o"]["prediction"]["kind"] == "probs"
    typed = preview.run(graph, {"id": "reviews", "context": 96}, text="not bad at all.")
    assert typed["typed"] and typed["nodes"]["o"]["prediction"]["target"] == -1
    assert typed["nodes"]["o"]["why"]["kind"] == "tokens" and len(typed["nodes"]["o"]["why"]["values"]) == len("not bad at all.")
