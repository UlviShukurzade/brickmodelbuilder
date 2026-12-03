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


# ---------------------------------------------------------------- the smaller models (2026-12-03, second round)
def heads_of(z, n, H):
    return z.view(z.shape[0], n, H, z.shape[-1] // H).transpose(1, 2)


def test_gpt_neo_matches_reference():
    """GPT-Neo doesn't scale its attention scores; Brick's attention does, so the queries are scaled up instead."""
    d, H, L, V, P = 16, 4, 2, 40, 32
    p0 = "transformer."
    t = {p0 + "wte.weight": rand(V, d), p0 + "wpe.weight": rand(P, d), **norm(p0 + "ln_f", d)}
    for i in range(L):
        p = f"{p0}h.{i}."
        t |= {**norm(p + "ln_1", d), **norm(p + "ln_2", d), p + "mlp.c_fc.weight": rand(4 * d, d), p + "mlp.c_fc.bias": rand(4 * d),
              p + "mlp.c_proj.weight": rand(d, 4 * d), p + "mlp.c_proj.bias": rand(d),
              p + "attn.attention.out_proj.weight": rand(d, d), p + "attn.attention.out_proj.bias": rand(d),
              p + "attn.attention.bias": torch.ones(1, 1, P, P, dtype=torch.bool)}
        t |= {p + f"attn.attention.{x}_proj.weight": rand(d, d, scale=0.5) for x in "qkv"}
    cfg = {"model_type": "gpt_neo", "hidden_size": d, "num_heads": H, "num_layers": L, "max_position_embeddings": P,
           "vocab_size": V, "activation_function": "gelu_new", "window_size": 256}
    m = open_model("test/tiny-neo", "gpt_neo", cfg, t)
    gm, _ = build(m, (12,), "long")
    ids = torch.randint(0, V, (2, 12), generator=g)
    T = 12
    x = t[p0 + "wte.weight"][ids] + t[p0 + "wpe.weight"][:T]
    for i in range(L):
        p = f"{p0}h.{i}."
        h = F.layer_norm(x, (d,), t[p + "ln_1.weight"], t[p + "ln_1.bias"], 1e-5)
        q, k, v = (heads_of(h @ t[p + f"attn.attention.{n}_proj.weight"].T, T, H) for n in "qkv")
        att = (q @ k.transpose(-2, -1)).masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf")).softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(2, T, d)
        x = x + y @ t[p + "attn.attention.out_proj.weight"].T + t[p + "attn.attention.out_proj.bias"]
        h = F.layer_norm(x, (d,), t[p + "ln_2.weight"], t[p + "ln_2.bias"], 1e-5)
        x = x + F.gelu(h @ t[p + "mlp.c_fc.weight"].T + t[p + "mlp.c_fc.bias"], approximate="tanh") @ t[p + "mlp.c_proj.weight"].T \
            + t[p + "mlp.c_proj.bias"]
    want = F.layer_norm(x, (d,), t[p0 + "ln_f.weight"], t[p0 + "ln_f.bias"], 1e-5) @ t[p0 + "wte.weight"].T
    with torch.no_grad():
        assert torch.allclose(gm(ids), want, atol=1e-4)


def test_bert_matches_reference():
    d, H, L, V, P, FF = 16, 2, 2, 40, 32, 32
    e = "bert.embeddings."
    t = {e + "word_embeddings.weight": rand(V, d), e + "position_embeddings.weight": rand(P, d),
         e + "token_type_embeddings.weight": rand(2, d), **norm(e + "LayerNorm", d),
         "bert.pooler.dense.weight": rand(d, d), "bert.pooler.dense.bias": rand(d), "classifier.weight": rand(2, d),
         "classifier.bias": rand(2)}
    for i in range(L):
        p = f"bert.encoder.layer.{i}."
        for n in ("attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense"):
            t |= {p + n + ".weight": rand(d, d), p + n + ".bias": rand(d)}
        t |= {p + "intermediate.dense.weight": rand(FF, d), p + "intermediate.dense.bias": rand(FF),
              p + "output.dense.weight": rand(d, FF), p + "output.dense.bias": rand(d),
              **norm(p + "attention.output.LayerNorm", d), **norm(p + "output.LayerNorm", d)}
    cfg = {"model_type": "bert", "hidden_size": d, "num_attention_heads": H, "num_hidden_layers": L, "intermediate_size": FF,
           "vocab_size": V, "max_position_embeddings": P, "hidden_act": "gelu", "id2label": {"0": "negative", "1": "positive"}}
    m = open_model("test/tiny-bert", "bert", cfg, t)
    gm, _ = build(m, (10,), "long")
    ids = torch.randint(0, V, (3, 10), generator=g)
    T = 10
    ln = lambda z, name: F.layer_norm(z, (d,), t[name + ".weight"], t[name + ".bias"], 1e-12)  # noqa: E731
    lin = lambda z, name: z @ t[name + ".weight"].T + t[name + ".bias"]  # noqa: E731
    x = ln(t[e + "word_embeddings.weight"][ids] + t[e + "position_embeddings.weight"][:T] + t[e + "token_type_embeddings.weight"][0],
           e + "LayerNorm")
    for i in range(L):
        p = f"bert.encoder.layer.{i}."
        q, k, v = (heads_of(lin(x, p + f"attention.self.{n}"), T, H) for n in ("query", "key", "value"))
        y = ((q @ k.transpose(-2, -1) / math.sqrt(d // H)).softmax(-1) @ v).transpose(1, 2).reshape(3, T, d)
        x = ln(x + lin(y, p + "attention.output.dense"), p + "attention.output.LayerNorm")
        x = ln(x + lin(F.gelu(lin(x, p + "intermediate.dense")), p + "output.dense"), p + "output.LayerNorm")
    want = lin(torch.tanh(lin(x[:, 0], "bert.pooler.dense")), "classifier")
    with torch.no_grad():
        assert torch.allclose(gm(ids), want, atol=1e-3)


def test_vit_matches_reference_and_shows_where_it_looks():
    d, H, L, FF, patch, size = 16, 2, 2, 32, 8, 32
    e = "vit.embeddings."
    n = (size // patch) ** 2
    t = {e + "cls_token": rand(1, 1, d), e + "position_embeddings": rand(1, n + 1, d),
         e + "patch_embeddings.projection.weight": rand(d, 3, patch, patch, scale=0.05), e + "patch_embeddings.projection.bias": rand(d),
         **norm("vit.layernorm", d), "classifier.weight": rand(5, d), "classifier.bias": rand(5)}
    for i in range(L):
        p = f"vit.encoder.layer.{i}."
        for nm in ("attention.attention.query", "attention.attention.key", "attention.attention.value", "attention.output.dense"):
            t |= {p + nm + ".weight": rand(d, d), p + nm + ".bias": rand(d)}
        t |= {p + "intermediate.dense.weight": rand(FF, d), p + "intermediate.dense.bias": rand(FF),
              p + "output.dense.weight": rand(d, FF), p + "output.dense.bias": rand(d),
              **norm(p + "layernorm_before", d), **norm(p + "layernorm_after", d)}
    cfg = {"model_type": "vit", "hidden_size": d, "num_attention_heads": H, "num_hidden_layers": L, "intermediate_size": FF,
           "patch_size": patch, "image_size": size, "hidden_act": "gelu", "id2label": {str(i): f"kind {i}" for i in range(5)}}
    m = open_model("test/tiny-vit", "vit", cfg, t)
    gm, _ = build(m)
    img = torch.randn(2, 3, size, size, generator=g)
    T = n + 1
    ln = lambda z, name: F.layer_norm(z, (d,), t[name + ".weight"], t[name + ".bias"], 1e-12)  # noqa: E731
    lin = lambda z, name: z @ t[name + ".weight"].T + t[name + ".bias"]  # noqa: E731
    x = F.conv2d(img, t[e + "patch_embeddings.projection.weight"], t[e + "patch_embeddings.projection.bias"], stride=patch)
    x = torch.cat([t[e + "cls_token"].expand(2, -1, -1), x.flatten(2).transpose(1, 2)], 1) + t[e + "position_embeddings"]
    for i in range(L):
        p = f"vit.encoder.layer.{i}."
        h = ln(x, p + "layernorm_before")
        q, k, v = (heads_of(lin(h, p + f"attention.attention.{nm}"), T, H) for nm in ("query", "key", "value"))
        x = x + lin(((q @ k.transpose(-2, -1) / math.sqrt(d // H)).softmax(-1) @ v).transpose(1, 2).reshape(2, T, d),
                    p + "attention.output.dense")
        x = x + lin(F.gelu(lin(ln(x, p + "layernorm_after"), p + "intermediate.dense")), p + "output.dense")
    want = lin(ln(x, "vit.layernorm")[:, 0], "classifier")
    with torch.no_grad():
        assert torch.allclose(gm(img), want, atol=1e-3)

    # in the preview, each block says where its class token looks: a grid of patches per head
    w = torch.rand(H, T, T).softmax(-1)
    pm = preview._patch_map(w)
    assert pm["grid"] == size // patch and pm["heads"] == H
    assert preview._patch_map(torch.rand(H, 7, 7)) is None  # not a class token plus a square grid


def test_cifar_resnet_from_timm_matches_reference():
    """timm's layout; a 3×3 first filter means the small-photo version: no shrinking at the start."""
    t = {"conv1.weight": rand(8, 3, 3, 3), **bn("bn1", 8),
         "layer1.0.conv1.weight": rand(8, 8, 3, 3), **bn("layer1.0.bn1", 8), "layer1.0.conv2.weight": rand(8, 8, 3, 3),
         **bn("layer1.0.bn2", 8), "layer2.0.conv1.weight": rand(16, 8, 3, 3), **bn("layer2.0.bn1", 16),
         "layer2.0.conv2.weight": rand(16, 16, 3, 3), **bn("layer2.0.bn2", 16), "layer2.0.downsample.0.weight": rand(16, 8, 1, 1),
         **bn("layer2.0.downsample.1", 16), "fc.weight": rand(10, 16), "fc.bias": rand(10)}
    cfg = {"architecture": "resnet18", "num_classes": 10, "input_size": [3, 32, 32], "mean": [0.5] * 3, "std": [0.25] * 3}
    m = open_model("test/tiny-cifar-resnet", "timm_resnet", cfg, t)
    assert m["prepare"]["size"] == 32 and m["dataset"]["prepare"]["mean"] == [0.5] * 3
    gm, _ = build(m)

    def cbn(x, conv, b_, stride, relu):
        x = F.conv2d(x, t[conv], stride=stride, padding=t[conv].shape[-1] // 2)
        x = F.batch_norm(x, t[b_ + ".running_mean"], t[b_ + ".running_var"], t[b_ + ".weight"], t[b_ + ".bias"], False, 0.0, 1e-5)
        return F.relu(x) if relu else x

    x = torch.randn(2, 3, 32, 32, generator=g)
    h = cbn(x, "conv1.weight", "bn1", 1, True)  # no max pool
    h = F.relu(h + cbn(cbn(h, "layer1.0.conv1.weight", "layer1.0.bn1", 1, True), "layer1.0.conv2.weight", "layer1.0.bn2", 1, False))
    h = F.relu(cbn(h, "layer2.0.downsample.0.weight", "layer2.0.downsample.1", 2, False)
               + cbn(cbn(h, "layer2.0.conv1.weight", "layer2.0.bn1", 2, True), "layer2.0.conv2.weight", "layer2.0.bn2", 1, False))
    want = h.mean((2, 3)) @ t["fc.weight"].T + t["fc.bias"]
    with torch.no_grad():
        assert torch.allclose(gm(x), want, atol=1e-4)


def test_mobilenetv2_from_timm_matches_reference():
    """Seven stages of one block each: widen, filter every map on its own, narrow, and skip when sizes match."""
    rw = lambda *shape: rand(*shape, scale=0.3)  # noqa: E731

    def bn(prefix, c):  # numbers kept near 1 through every block, so neither ReLU6's 0 nor its 6 flattens them
        return {f"{prefix}.weight": 1 + rand(c, scale=0.1), f"{prefix}.bias": 0.5 + rand(c, scale=0.3),
                f"{prefix}.running_mean": torch.zeros(c), f"{prefix}.running_var": torch.ones(c),
                f"{prefix}.num_batches_tracked": torch.tensor(3)}

    chans = [(8, 8), (8, 12), (12, 12), (12, 16), (16, 16), (16, 20), (20, 20)]  # (in, out) per stage
    t = {"conv_stem.weight": rw(8, 3, 3, 3), **bn("bn1", 8), "conv_head.weight": rw(24, 20, 1, 1), **bn("bn2", 24),
         "classifier.weight": rw(5, 24), "classifier.bias": rw(5)}
    t |= {"blocks.0.0.conv_dw.weight": rw(8, 1, 3, 3), **bn("blocks.0.0.bn1", 8), "blocks.0.0.conv_pw.weight": rw(8, 8, 1, 1),
          **bn("blocks.0.0.bn2", 8)}
    for si, (ci, co) in enumerate(chans[1:], start=1):
        p, mid = f"blocks.{si}.0", ci * 2
        t |= {f"{p}.conv_pw.weight": rw(mid, ci, 1, 1), **bn(f"{p}.bn1", mid), f"{p}.conv_dw.weight": rw(mid, 1, 3, 3),
              **bn(f"{p}.bn2", mid), f"{p}.conv_pwl.weight": rw(co, mid, 1, 1), **bn(f"{p}.bn3", co)}
    cfg = {"architecture": "mobilenetv2_100", "num_classes": 5, "input_size": [3, 64, 64]}
    m = open_model("test/tiny-mobilenet", "timm_mobilenetv2", cfg, t)
    gm, an = build(m)
    assert sum(1 for r in an.nodes.values() if r.pretrained) == 2 + 4 + 6 * 6 + 2 + 1  # every conv, batch norm and the last Linear
    assert m["labels"] == [f"class {i}" for i in range(1, 6)]  # no names in its config: numbered

    def bnf(x, b_):
        return F.batch_norm(x, t[b_ + ".running_mean"], t[b_ + ".running_var"], t[b_ + ".weight"], t[b_ + ".bias"], False, 0.0, 1e-5)

    x = torch.randn(2, 3, 64, 64, generator=g)
    h = F.relu6(bnf(F.conv2d(x, t["conv_stem.weight"], stride=2, padding=1), "bn1"))
    y = F.relu6(bnf(F.conv2d(h, t["blocks.0.0.conv_dw.weight"], padding=1, groups=8), "blocks.0.0.bn1"))
    h = h + bnf(F.conv2d(y, t["blocks.0.0.conv_pw.weight"]), "blocks.0.0.bn2")  # same size in and out: timm skips around it
    for si, (ci, co) in enumerate(chans[1:], start=1):
        p, stride = f"blocks.{si}.0", [1, 2, 2, 2, 1, 2, 1][si]
        y = F.relu6(bnf(F.conv2d(h, t[f"{p}.conv_pw.weight"]), f"{p}.bn1"))
        y = F.relu6(bnf(F.conv2d(y, t[f"{p}.conv_dw.weight"], stride=stride, padding=1, groups=ci * 2), f"{p}.bn2"))
        y = bnf(F.conv2d(y, t[f"{p}.conv_pwl.weight"]), f"{p}.bn3")
        h = h + y if stride == 1 and ci == co else y
    h = F.relu6(bnf(F.conv2d(h, t["conv_head.weight"]), "bn2")).mean((2, 3))
    want = h @ t["classifier.weight"].T + t["classifier.bias"]
    with torch.no_grad():
        got = gm(x)
    assert (want[0] - want[1]).abs().max() > 1e-2  # the two inputs really give different answers
    assert torch.allclose(got, want, atol=1e-4)
