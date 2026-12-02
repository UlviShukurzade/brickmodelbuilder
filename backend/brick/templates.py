"""Starter models shown in the 'New project' gallery."""

from __future__ import annotations

import copy

STEP_Y = 96


def chain(items: list, x: float = 0, y0: float = 0, prefix: str = "n") -> tuple[list[dict], list[dict]]:
    """[(type, params), ...] -> vertically stacked nodes wired in sequence."""
    nodes, edges = [], []
    for i, (t, p) in enumerate(items):
        nid = f"{prefix}{i}"
        nodes.append({"id": nid, "type": t, "params": p, "position": {"x": x, "y": y0 + i * STEP_Y}})
        if i:
            edges.append({"id": f"e{prefix}{i}", "source": f"{prefix}{i - 1}", "target": nid})
    return nodes, edges


def _mlp_spirals():
    n, e = chain([
        ("Input", {"shape": [2], "dtype": "float"}),
        ("Linear", {"out_features": 64}), ("ReLU", {}),
        ("Linear", {"out_features": 64}), ("ReLU", {}),
        ("Linear", {"out_features": 3}),
        ("Output", {}),
    ])
    return {"nodes": n, "edges": e}


def _cnn_mnist():
    n, e = chain([
        ("Input", {"shape": [1, 28, 28], "dtype": "float"}),
        ("Conv2d", {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": "same"}), ("ReLU", {}),
        ("MaxPool2d", {"kernel_size": 2, "stride": 0}),
        ("Conv2d", {"out_channels": 64, "kernel_size": 3, "stride": 1, "padding": "same"}), ("ReLU", {}),
        ("MaxPool2d", {"kernel_size": 2, "stride": 0}),
        ("Flatten", {}),
        ("Linear", {"out_features": 128}), ("ReLU", {}), ("Dropout", {"p": 0.3}),
        ("Linear", {"out_features": 10}),
        ("Output", {}),
    ])
    return {"nodes": n, "edges": e}


def _resnet_cifar():
    conv = lambda c: ("Conv2d", {"out_channels": c, "kernel_size": 3, "stride": 1, "padding": "same"})
    n, e = chain([
        ("Input", {"shape": [3, 32, 32], "dtype": "float"}),
        conv(64), ("BatchNorm", {}), ("ReLU", {}),            # n1-n3  stem
        conv(64), ("BatchNorm", {}), ("ReLU", {}),            # n4-n6  block
        conv(64), ("BatchNorm", {}),                          # n7-n8
        ("Add", {}), ("ReLU", {}),                            # n9-n10 residual
        ("MaxPool2d", {"kernel_size": 2, "stride": 0}),        # n11
        conv(128), ("BatchNorm", {}), ("ReLU", {}),           # n12-n14
        ("MaxPool2d", {"kernel_size": 2, "stride": 0}),        # n15
        conv(256), ("BatchNorm", {}), ("ReLU", {}),           # n16-n18
        ("GlobalAvgPool", {}),
        ("Dropout", {"p": 0.2}),
        ("Linear", {"out_features": 10}),
        ("Output", {}),
    ])
    for nd in n[4:9]:  # shift the block right so the skip connection is visible
        nd["position"]["x"] = 140
    n[9]["position"]["x"] = 40
    e.append({"id": "eskip", "source": "n3", "target": "n9"})
    return {"nodes": n, "edges": e}


def _tabular():
    n, e = chain([
        ("Input", {"shape": [8], "dtype": "float"}),
        ("Linear", {"out_features": 64}), ("ReLU", {}), ("Dropout", {"p": 0.2}),
        ("Linear", {"out_features": 32}), ("ReLU", {}),
        ("Linear", {"out_features": 2}),
        ("Output", {}),
    ])
    return {"nodes": n, "edges": e}


def _lstm_sine():
    n, e = chain([
        ("Input", {"shape": [30, 1], "dtype": "float"}),
        ("LSTM", {"hidden_size": 64, "num_layers": 1, "bidirectional": False, "output": "last"}),
        ("Linear", {"out_features": 32}), ("ReLU", {}),
        ("Linear", {"out_features": 1}),
        ("Output", {}),
    ])
    return {"nodes": n, "edges": e}


def _transformer_mnist():
    # each image row (28 pixels) is one "token": the transformer reads the digit like a 28-word sentence
    n, e = chain([
        ("Input", {"shape": [1, 28, 28], "dtype": "float"}),
        ("Reshape", {"shape": [28, 28]}),
        ("Linear", {"out_features": 64, "bias": True}),
        ("PositionalEmbedding", {"max_len": 28}),
        ("TransformerBlock", {"nhead": 4, "dim_feedforward": 128, "dropout": 0.1, "causal": False}),
        ("TransformerBlock", {"nhead": 4, "dim_feedforward": 128, "dropout": 0.1, "causal": False}),
        ("SequencePool", {"mode": "mean"}),
        ("Linear", {"out_features": 10, "bias": True}),
        ("Output", {}),
    ])
    return {"nodes": n, "edges": e}


def _tiny_gpt():
    from .datasets import describe

    vocab = describe({"id": "stories"})["vocab_size"]  # one token per distinct character
    block = {"nhead": 4, "dim_feedforward": 512, "dropout": 0.1, "causal": True}
    n, e = chain([
        ("Input", {"shape": [64], "dtype": "long"}),
        ("Embedding", {"num_embeddings": vocab, "embedding_dim": 128}),
        ("PositionalEmbedding", {"max_len": 256}),
        ("TransformerBlock", dict(block)),
        ("TransformerBlock", dict(block)),
        ("LayerNorm", {}),
        ("Linear", {"out_features": vocab, "bias": True}),
        ("Output", {}),
    ])
    return {"nodes": n, "edges": e}


def _blank():
    n, e = chain([("Input", {"shape": [2], "dtype": "float"}), ("Output", {})])
    n[1]["position"]["y"] = 300
    return {"nodes": n, "edges": []}


TEMPLATES = [
    {"id": "spirals", "name": "Spiral classifier", "subtitle": "MLP · 2 hidden layers",
     "description": "Learn to untangle three spiral arms and watch the decision boundary form live.",
     "graph": _mlp_spirals, "dataset": {"id": "spirals"},
     "training": {"epochs": 60, "batch_size": 64, "lr": 0.01}},
    {"id": "mnist", "name": "Digit recognizer", "subtitle": "CNN · MNIST",
     "description": "Classic convolutional net for handwritten digits. ~99% accuracy in a few epochs. Draw your own digits after deploying.",
     "graph": _cnn_mnist, "dataset": {"id": "mnist"},
     "training": {"epochs": 3, "batch_size": 128, "lr": 0.001}},
    {"id": "cifar", "name": "Mini ResNet", "subtitle": "Residual CNN · CIFAR-10",
     "description": "Conv blocks with BatchNorm and a skip connection, for color photos.",
     "graph": _resnet_cifar, "dataset": {"id": "cifar10"},
     "training": {"epochs": 10, "batch_size": 128, "lr": 0.002, "optimizer": "adamw", "scheduler": "cosine", "augment": True}},
    {"id": "transformer", "name": "Digit transformer", "subtitle": "Transformer · MNIST",
     "description": "Reads each image row by row, like words in a sentence, and uses attention to decide. "
                    "The same blocks as GPT, on a problem you can draw.",
     "graph": _transformer_mnist, "dataset": {"id": "mnist"},
     "training": {"epochs": 3, "batch_size": 128, "lr": 0.001}},
    {"id": "gpt", "name": "Tiny GPT", "subtitle": "Language model · writes text",
     "description": "A small GPT that learns to write by predicting the next character. "
                    "Train it on stories (or your own .txt) and watch gibberish turn into sentences.",
     "graph": _tiny_gpt, "dataset": {"id": "stories", "context": 64},
     "training": {"epochs": 6, "batch_size": 64, "lr": 0.002, "optimizer": "adamw", "scheduler": "cosine", "clip_grad": 1.0}},
    {"id": "tabular", "name": "Table predictor", "subtitle": "MLP · your CSV",
     "description": "Upload a spreadsheet, pick the column to predict, train. Works for classification and regression.",
     "graph": _tabular, "dataset": None, "training": {"epochs": 30, "batch_size": 32, "lr": 0.001}},
    {"id": "forecast", "name": "Wave forecaster", "subtitle": "LSTM · sequences",
     "description": "A recurrent network that predicts the next point of a signal.",
     "graph": _lstm_sine, "dataset": {"id": "sine"}, "training": {"epochs": 15, "batch_size": 64, "lr": 0.003}},
    {"id": "blank", "name": "Blank canvas", "subtitle": "Start from scratch",
     "description": "Just an Input and an Output. Drag bricks in from the left.",
     "graph": _blank, "dataset": None, "training": {}},
]


def list_templates() -> list[dict]:
    return [{k: v for k, v in t.items() if k != "graph"} | {"graph": t["graph"]()} for t in TEMPLATES]


def get_template(tid: str) -> dict:
    for t in TEMPLATES:
        if t["id"] == tid:
            return copy.deepcopy({k: v for k, v in t.items() if k != "graph"} | {"graph": t["graph"]()})
    raise KeyError(tid)
