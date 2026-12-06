"""The brick registry: every layer the visual editor can place.

Each brick knows
  * which parameters the user can edit (rendered as a form in the inspector),
  * how to build a real torch module from those parameters and the *input shapes*
    (so users never type in_features / in_channels by hand),
  * how to write itself as readable PyTorch code for export.

Shapes here never include the batch dimension.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from torch import nn

from . import formula as Fm
from . import modules as M

Shape = tuple[int, ...]


class BrickError(Exception):
    """A user-facing problem with one brick (wrong input shape, bad parameter, ...)."""


@dataclass
class Param:
    name: str
    kind: str  # int | float | bool | choice | shape
    default: Any
    label: str = ""
    help: str = ""
    choices: list[Any] | None = None
    min: float | None = None
    max: float | None = None


# make(params, input_shapes) -> (module, init_code or None)
Maker = Callable[[dict, list[Shape]], tuple[nn.Module, str | None]]
# expr(input_vars, params) -> python expression used in generated forward()
Expr = Callable[[list[str], dict], str]


@dataclass
class Brick:
    type: str
    label: str
    category: str
    description: str
    params: list[Param] = field(default_factory=list)
    min_inputs: int = 1
    max_inputs: int = 1  # -1 = any number
    make: Maker | None = None
    expr: Expr | None = None
    helper: str | None = None  # name of a class in modules.py the exported code needs
    # forward_code(input_vars, params, step_name) -> python expression for the generated forward(),
    # for bricks whose module only holds weights and whose math is written out (Custom activation)
    forward_code: Callable[[list[str], dict, str], str] | None = None

    def public(self) -> dict:
        d = asdict(self)
        for k in ("make", "expr", "helper", "forward_code"):
            d.pop(k)
        return d


def P(name: str, kind: str, default: Any, label: str | None = None, **kw) -> Param:
    return Param(name, kind, default, label or name.replace("_", " ").capitalize(), **kw)


def call(fn: str, *args: Any, **kwargs: Any) -> str:
    parts = [repr(a) for a in args] + [f"{k}={v!r}" for k, v in kwargs.items()]
    return f"{fn}({', '.join(parts)})"


def fmt(shape: Shape) -> str:
    return "[" + ", ".join(str(s) for s in shape) + "]"


def need_rank(shape: Shape, ranks: tuple[int, ...], what: str, hint: str = "") -> None:
    if len(shape) not in ranks:
        msg = f"Expects {what}, but receives {fmt(shape)}."
        if hint:
            msg += " " + hint
        raise BrickError(msg)


def positive(params: dict, *names: str) -> None:
    for n in names:
        v = params.get(n)
        if not isinstance(v, (int, float)) or v <= 0:
            raise BrickError(f"'{n}' must be a positive number.")


def same_shapes(shapes: list[Shape], what: str) -> None:
    if len(set(shapes)) > 1:
        raise BrickError(f"{what} needs all inputs to have the same shape, got " + ", ".join(fmt(s) for s in shapes) + ".")


REGISTRY: dict[str, Brick] = {}


def register(b: Brick) -> Brick:
    REGISTRY[b.type] = b
    return b


# ---------------------------------------------------------------- data
register(Brick(
    "Input", "Input", "Data",
    "Where data enters the model. Its shape is filled in from the dataset you pick on the Train tab.",
    params=[
        P("shape", "shape", [2], help="Shape of one example, without the batch dimension (e.g. 1,28,28 for a grayscale image)."),
        P("dtype", "choice", "float", "Data type", choices=["float", "long"], help="'long' for integer token ids (text), 'float' for everything else."),
    ],
    min_inputs=0, max_inputs=0,
))

register(Brick(
    "Output", "Output", "Data",
    "The model's prediction. For classification it should have one value per class.",
    min_inputs=1, max_inputs=1,
))


# ---------------------------------------------------------------- dense
def _linear(p: dict, s: list[Shape]):
    positive(p, "out_features")
    need_rank(s[0], (1, 2, 3, 4), "a tensor")
    fin, fout, bias = s[0][-1], int(p["out_features"]), bool(p.get("bias", True))
    kw = {} if bias else {"bias": False}
    return nn.Linear(fin, fout, bias=bias), call("nn.Linear", fin, fout, **kw)


register(Brick(
    "Linear", "Linear", "Dense",
    "Fully connected layer: every input value connects to every output unit. Works on the last dimension.",
    params=[P("out_features", "int", 64, "Units", min=1), P("bias", "bool", True)],
    make=_linear,
))


def _embedding(p: dict, s: list[Shape]):
    positive(p, "num_embeddings", "embedding_dim")
    n, d = int(p["num_embeddings"]), int(p["embedding_dim"])
    return nn.Embedding(n, d), call("nn.Embedding", n, d)


register(Brick(
    "Embedding", "Embedding", "Dense",
    "Turns integer token ids into learned vectors: [seq] → [seq, dim]. Needs an Input of type 'long'.",
    params=[P("num_embeddings", "int", 10000, "Vocabulary size", min=1), P("embedding_dim", "int", 64, "Vector size", min=1)],
    make=_embedding,
))


# ---------------------------------------------------------------- convolution
def _pad(p: dict, k: int) -> int:
    pad = p.get("padding", "same")
    return k // 2 if pad == "same" else 0


def _groups(p: dict, cin: int, cout: int) -> int:
    g = int(p.get("groups") or 1)
    if g < 1 or cin % g or cout % g:
        raise BrickError(f"Groups must divide both the maps coming in ({cin}) and the filters ({cout}).")
    return g


def _conv2d(p: dict, s: list[Shape]):
    positive(p, "out_channels", "kernel_size", "stride")
    need_rank(s[0], (3,), "an image-like input [channels, height, width]",
              "If you flattened earlier, remove the Flatten or add a Reshape.")
    cin, cout, k, st = s[0][0], int(p["out_channels"]), int(p["kernel_size"]), int(p["stride"])
    pad, bias, groups = _pad(p, k), bool(p.get("bias", True)), _groups(p, cin, cout)
    kw = {"kernel_size": k}
    if st != 1:
        kw["stride"] = st
    if pad:
        kw["padding"] = pad
    if groups != 1:
        kw["groups"] = groups
    if not bias:
        kw["bias"] = False
    return nn.Conv2d(cin, cout, k, stride=st, padding=pad, groups=groups, bias=bias), call("nn.Conv2d", cin, cout, **kw)


CONV_PARAMS = [
    P("out_channels", "int", 32, "Filters", min=1),
    P("kernel_size", "int", 3, "Kernel size", min=1),
    P("stride", "int", 1, min=1),
    P("padding", "choice", "same", choices=["same", "valid"], help="'same' keeps height/width (at stride 1); 'valid' shrinks them."),
    P("bias", "bool", True, help="One extra learned number per filter. Often off when a Batch Norm follows, since it cancels it anyway."),
    P("groups", "int", 1, min=1, help="Splits the maps into groups that don't mix. Set it to the number of maps coming in for a "
                                      "depthwise conv: one small filter per map, far cheaper (MobileNet's trick)."),
]

register(Brick(
    "Conv2d", "Conv 2D", "Convolution",
    "Slides learned filters over an image to detect local patterns like edges and textures.",
    params=CONV_PARAMS, make=_conv2d,
))


def _conv1d(p: dict, s: list[Shape]):
    positive(p, "out_channels", "kernel_size", "stride")
    need_rank(s[0], (2,), "a sequence input [channels, length]")
    cin, cout, k, st = s[0][0], int(p["out_channels"]), int(p["kernel_size"]), int(p["stride"])
    pad, bias, groups = _pad(p, k), bool(p.get("bias", True)), _groups(p, cin, cout)
    kw = {"kernel_size": k}
    if st != 1:
        kw["stride"] = st
    if pad:
        kw["padding"] = pad
    if groups != 1:
        kw["groups"] = groups
    if not bias:
        kw["bias"] = False
    return nn.Conv1d(cin, cout, k, stride=st, padding=pad, groups=groups, bias=bias), call("nn.Conv1d", cin, cout, **kw)


register(Brick(
    "Conv1d", "Conv 1D", "Convolution",
    "Convolution over a sequence or signal [channels, length].",
    params=CONV_PARAMS, make=_conv1d,
))


def _deconv2d(p: dict, s: list[Shape]):
    positive(p, "out_channels", "kernel_size", "stride")
    need_rank(s[0], (3,), "an image-like input [channels, height, width]")
    cin, cout, k, st = s[0][0], int(p["out_channels"]), int(p["kernel_size"]), int(p["stride"])
    return nn.ConvTranspose2d(cin, cout, k, stride=st), call("nn.ConvTranspose2d", cin, cout, kernel_size=k, stride=st)


register(Brick(
    "ConvTranspose2d", "Upsample Conv", "Convolution",
    "Transposed convolution: grows height/width (stride 2 doubles them). Used in decoders and autoencoders.",
    params=[P("out_channels", "int", 16, "Filters", min=1), P("kernel_size", "int", 2, min=1), P("stride", "int", 2, min=1)],
    make=_deconv2d,
))


# ---------------------------------------------------------------- pooling
def _pool(cls_name: str):
    def make(p: dict, s: list[Shape]):
        positive(p, "kernel_size")
        need_rank(s[0], (3,), "an image-like input [channels, height, width]")
        k = int(p["kernel_size"])
        st = int(p.get("stride") or 0) or k
        pad = int(p.get("padding") or 0)
        if pad < 0 or pad > k // 2:
            raise BrickError(f"Padding can be at most half the window ({k // 2} for a {k}×{k} window).")
        if s[0][1] + 2 * pad < k or s[0][2] + 2 * pad < k:
            raise BrickError(f"Image {s[0][1]}×{s[0][2]} is smaller than the {k}×{k} pooling window.")
        cls = getattr(nn, cls_name)
        kw = {"kernel_size": k} if st == k else {"kernel_size": k, "stride": st}
        if pad:
            kw["padding"] = pad
        return cls(k, stride=st, padding=pad), call(f"nn.{cls_name}", **kw)
    return make


POOL_PARAMS = [P("kernel_size", "int", 2, "Window", min=1), P("stride", "int", 0, help="0 = same as window.", min=0),
               P("padding", "int", 0, min=0, help="A border added around the image first, so the window can also sit on the edges.")]

register(Brick("MaxPool2d", "Max Pool", "Pooling",
               "Downsamples an image by keeping the largest value in each window (2 halves height and width).",
               params=POOL_PARAMS, make=_pool("MaxPool2d")))
register(Brick("AvgPool2d", "Avg Pool", "Pooling",
               "Downsamples an image by averaging each window.",
               params=POOL_PARAMS, make=_pool("AvgPool2d")))


def _gap(p: dict, s: list[Shape]):
    need_rank(s[0], (3,), "an image-like input [channels, height, width]")
    mod = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
    return mod, "nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())"


register(Brick("GlobalAvgPool", "Global Avg Pool", "Pooling",
               "Averages each channel over the whole image: [C, H, W] → [C]. A tidy way to go from conv layers to a classifier.",
               make=_gap))


# ---------------------------------------------------------------- activations
def _simple(cls_name: str, **fixed):
    def make(p: dict, s: list[Shape]):
        return getattr(nn, cls_name)(**fixed), call(f"nn.{cls_name}", **fixed)
    return make


for t, desc in [
    ("ReLU", "Keeps positive values, zeroes out negatives. The default choice."),
    ("GELU", "Smooth ReLU variant, popular in transformers."),
    ("ReLU6", "Like ReLU, but stops at 6. MobileNet uses it, so numbers stay small enough for cheap phone hardware."),
    ("SiLU", "x · sigmoid(x), a.k.a. Swish. Smooth and works well in deep nets."),
    ("Tanh", "Squashes values into (-1, 1)."),
    ("Sigmoid", "Squashes values into (0, 1)."),
]:
    register(Brick(t, t, "Activation", desc, make=_simple(t)))


def _formula(p: dict, s: list[Shape]):
    text = str(p.get("formula") or "").strip()
    try:
        tree = Fm.parse(text)
        used = Fm.uses(tree)
        if "x" not in used:
            raise Fm.FormulaError("The formula has to use x, the number coming in.")
        a, b = float(p.get("a", 1.0)), float(p.get("b", 1.0))
        Fm.check(tree, a, b)
    except Fm.FormulaError as e:
        raise BrickError(str(e)) from None
    kw = {k: v for k, v in (("a", a), ("b", b)) if k in used}
    return Fm.FormulaModule(text, **kw), (call("Formula", **kw) if kw else None)


def _formula_code(v: list[str], p: dict, name: str) -> str:
    return Fm.code(Fm.parse(str(p.get("formula") or "")), {"x": v[0], "a": f"self.{name}.a", "b": f"self.{name}.b"})


register(Brick("Formula", "Custom activation", "Activation",
               "Your own activation: type a formula in x, like x * sigmoid(x). Use a and b for numbers the model learns.",
               params=[P("formula", "text", "x * sigmoid(x)", "Formula",
                         help="x is each number coming in. You can use + - * / ^, numbers, pi, e, and abs exp log sqrt sin "
                              "cos tanh sigmoid relu softplus gelu max(·,·) min(·,·). a and b are numbers the model learns."),
                       P("a", "float", 1.0, "a starts at", help="Where the learned number a starts, if the formula uses it."),
                       P("b", "float", 1.0, "b starts at", help="Where the learned number b starts, if the formula uses it.")],
               make=_formula, forward_code=_formula_code))


def _leaky(p: dict, s: list[Shape]):
    slope = float(p.get("negative_slope", 0.01))
    return nn.LeakyReLU(slope), call("nn.LeakyReLU", slope)


register(Brick("LeakyReLU", "LeakyReLU", "Activation", "Like ReLU but lets a small slope through for negative values.",
               params=[P("negative_slope", "float", 0.01, "Negative slope", min=0)], make=_leaky))


def _softmax(p: dict, s: list[Shape]):
    return nn.Softmax(dim=-1), call("nn.Softmax", dim=-1)


register(Brick("Softmax", "Softmax", "Activation",
               "Turns scores into probabilities that sum to 1. Not needed before the Output for classification — training applies it for you.",
               make=_softmax))


# ---------------------------------------------------------------- normalization & regularization
def _batchnorm(p: dict, s: list[Shape]):
    shape = s[0]
    if len(shape) == 3:
        return nn.BatchNorm2d(shape[0]), call("nn.BatchNorm2d", shape[0])
    if len(shape) in (1, 2):
        return nn.BatchNorm1d(shape[0]), call("nn.BatchNorm1d", shape[0])
    raise BrickError(f"BatchNorm can't handle input {fmt(shape)}.")


register(Brick("BatchNorm", "Batch Norm", "Normalization",
               "Normalizes activations over the batch. Speeds up and stabilizes training of conv nets and MLPs.",
               make=_batchnorm))


def _layernorm(p: dict, s: list[Shape]):
    d = s[0][-1]
    return nn.LayerNorm(d), call("nn.LayerNorm", d)


register(Brick("LayerNorm", "Layer Norm", "Normalization",
               "Normalizes over the feature dimension of each example. Standard in transformers and RNNs.",
               make=_layernorm))


def _dropout(p: dict, s: list[Shape]):
    rate = float(p.get("p", 0.5))
    if not 0 <= rate < 1:
        raise BrickError("Dropout rate must be between 0 and 1.")
    return nn.Dropout(rate), call("nn.Dropout", rate)


register(Brick("Dropout", "Dropout", "Normalization",
               "Randomly zeroes values during training to fight overfitting. Does nothing at prediction time.",
               params=[P("p", "float", 0.3, "Drop rate", min=0, max=0.95)], make=_dropout))


# ---------------------------------------------------------------- shape
def _flatten(p: dict, s: list[Shape]):
    return nn.Flatten(), "nn.Flatten()"


register(Brick("Flatten", "Flatten", "Shape",
               "Unrolls everything into one long vector, e.g. [32, 7, 7] → [1568]. Use between conv and Linear layers.",
               make=_flatten))


def _reshape(p: dict, s: list[Shape]):
    target = [int(v) for v in p.get("shape") or []]
    if not target:
        raise BrickError("Set a target shape, e.g. 1,28,28.")
    n_in = 1
    for v in s[0]:
        n_in *= v
    if target.count(-1) > 1:
        raise BrickError("Only one dimension can be -1.")
    known = 1
    for v in target:
        if v != -1:
            known *= v
    if -1 in target:
        if known == 0 or n_in % known:
            raise BrickError(f"Can't reshape {fmt(s[0])} ({n_in} values) into {fmt(tuple(target))}.")
    elif known != n_in:
        raise BrickError(f"Can't reshape {fmt(s[0])} ({n_in} values) into {fmt(tuple(target))} ({known} values).")
    return M.Reshape(target), None


register(Brick("Reshape", "Reshape", "Shape",
               "Rearranges values into a new shape with the same total size. One dimension may be -1 (inferred).",
               params=[P("shape", "shape", [1, 28, 28], "Target shape")],
               make=_reshape,
               expr=lambda v, p: f"{v[0]}.reshape({v[0]}.size(0), {', '.join(str(int(x)) for x in p['shape'])})"))


def _to_sequence(p: dict, s: list[Shape]):
    need_rank(s[0], (3,), "maps [channels, height, width]")
    return M.ToSequence(), None


register(Brick("ToSequence", "Maps to positions", "Shape",
               "Turns maps into a sequence: every spot of the picture becomes one position, with one number per map. "
               "[C, H, W] → [H×W, C]. How a vision transformer turns patches of a photo into 'words'.",
               make=_to_sequence, expr=lambda v, p: f"{v[0]}.flatten(2).transpose(1, 2)"))


# ---------------------------------------------------------------- merge
def _add(p: dict, s: list[Shape]):
    same_shapes(s, "Add")
    return M.Add(), None


register(Brick("Add", "Add", "Merge",
               "Adds inputs element-wise. Wire a layer's input around it into Add to make a residual (skip) connection.",
               min_inputs=2, max_inputs=-1, make=_add, expr=lambda v, p: " + ".join(v)))


def _mul(p: dict, s: list[Shape]):
    same_shapes(s, "Multiply")
    return M.Multiply(), None


register(Brick("Multiply", "Multiply", "Merge", "Multiplies inputs element-wise (e.g. for gating).",
               min_inputs=2, max_inputs=-1, make=_mul, expr=lambda v, p: " * ".join(v)))


def _concat(p: dict, s: list[Shape]):
    dim = int(p.get("dim", 1))
    rank = len(s[0])
    if any(len(x) != rank for x in s):
        raise BrickError("Concat inputs must have the same number of dimensions, got " + ", ".join(fmt(x) for x in s) + ".")
    axis = dim - 1 if dim > 0 else rank + dim
    if not 0 <= axis < rank:
        raise BrickError(f"dim {dim} is out of range for inputs of shape {fmt(s[0])}.")
    for x in s[1:]:
        if any(a != b for i, (a, b) in enumerate(zip(x, s[0])) if i != axis):
            raise BrickError("Concat inputs must match on every dimension except the joined one, got " + ", ".join(fmt(x) for x in s) + ".")
    return M.Concat(dim), None


register(Brick("Concat", "Concat", "Merge",
               "Joins inputs side by side along one dimension. Inputs are ordered left to right on the canvas.",
               params=[P("dim", "int", 1, "Join on dim", help="1 = channels/features (dim 0 is the batch). -1 = last dim.")],
               min_inputs=2, max_inputs=-1, make=_concat,
               expr=lambda v, p: f"torch.cat([{', '.join(v)}], dim={int(p.get('dim', 1))})"))


# ---------------------------------------------------------------- sequence
def _rnn(kind: str):
    def make(p: dict, s: list[Shape]):
        positive(p, "hidden_size", "num_layers")
        need_rank(s[0], (2,), "a sequence [length, features]", "Put an Embedding before it for text, or a Reshape.")
        h, n = int(p["hidden_size"]), int(p["num_layers"])
        bi, seq = bool(p.get("bidirectional")), p.get("output") == "sequence"
        mod = M.RNNBlock(kind, s[0][1], h, num_layers=n, bidirectional=bi, return_sequence=seq)
        return mod, call("RNNBlock", kind, s[0][1], h, num_layers=n, bidirectional=bi, return_sequence=seq)
    return make


RNN_PARAMS = [
    P("hidden_size", "int", 128, "Hidden size", min=1),
    P("num_layers", "int", 1, "Layers", min=1, max=8),
    P("bidirectional", "bool", False),
    P("output", "choice", "last", choices=["last", "sequence"], help="'last' gives one vector per example; 'sequence' keeps every step."),
]

register(Brick("LSTM", "LSTM", "Sequence", "Recurrent layer that reads a sequence step by step and remembers long-range context.",
               params=RNN_PARAMS, make=_rnn("LSTM"), helper="RNNBlock"))
register(Brick("GRU", "GRU", "Sequence", "A lighter recurrent layer than LSTM, often just as good.",
               params=RNN_PARAMS, make=_rnn("GRU"), helper="RNNBlock"))


def _attn(p: dict, s: list[Shape]):
    positive(p, "num_heads")
    need_rank(s[0], (2,), "a sequence [length, dim]")
    d, h, dr = s[0][1], int(p["num_heads"]), float(p.get("dropout", 0.0))
    if d % h:
        raise BrickError(f"Vector size {d} must be divisible by the number of heads ({h}).")
    if p.get("causal"):
        return M.SelfAttention(d, h, dr, causal=True), call("SelfAttention", d, h, dropout=dr, causal=True)
    return M.SelfAttention(d, h, dr), call("SelfAttention", d, h, dropout=dr)


CAUSAL = P("causal", "bool", False, "Causal (GPT-style)",
           help="Each position only looks at earlier positions. Turn on for language models that predict the next character.")

register(Brick("SelfAttention", "Self-Attention", "Sequence",
               "Lets every position look at every other position. The core of transformers.",
               params=[P("num_heads", "int", 4, "Heads", min=1), P("dropout", "float", 0.0, min=0, max=0.9), CAUSAL],
               make=_attn, helper="SelfAttention"))


ACTIVATIONS = ("relu", "gelu", "gelu_tanh")


def _transformer(p: dict, s: list[Shape]):
    positive(p, "nhead", "dim_feedforward")
    need_rank(s[0], (2,), "a sequence [length, dim]")
    d, h, ff, dr = s[0][1], int(p["nhead"]), int(p["dim_feedforward"]), float(p.get("dropout", 0.1))
    if d % h:
        raise BrickError(f"Vector size {d} must be divisible by the number of heads ({h}).")
    norm_first, act = bool(p.get("norm_first")), p.get("activation") or "relu"
    if act not in ACTIVATIONS:
        raise BrickError(f"Activation must be one of {', '.join(ACTIVATIONS)}.")
    if norm_first or act != "relu":  # the options GPT-2 and BERT-style models need
        kw = dict(dim_feedforward=ff, dropout=dr, causal=bool(p.get("causal")), norm_first=norm_first, activation=act)
        return M.TransformerLayer(d, h, **kw), call("TransformerLayer", d, h, **kw)
    if p.get("causal"):  # same weights as the plain block, plus a mask that hides later positions
        mod = M.CausalTransformerLayer(d, h, dim_feedforward=ff, dropout=dr, batch_first=True)
        return mod, call("CausalTransformerLayer", d, h, dim_feedforward=ff, dropout=dr, batch_first=True)
    mod = nn.TransformerEncoderLayer(d, h, dim_feedforward=ff, dropout=dr, batch_first=True)
    return mod, call("nn.TransformerEncoderLayer", d, h, dim_feedforward=ff, dropout=dr, batch_first=True)


register(Brick("TransformerBlock", "Transformer Block", "Sequence",
               "A full transformer block: self-attention + feed-forward, with residuals and LayerNorm.",
               params=[P("nhead", "int", 4, "Heads", min=1), P("dim_feedforward", "int", 256, "Feed-forward size", min=1),
                       P("dropout", "float", 0.1, min=0, max=0.9), CAUSAL,
                       P("norm_first", "bool", False, "Normalize first",
                         help="Layer Norm before attention and before the feed-forward part, instead of after (as in GPT-2). "
                              "Deep stacks of blocks learn more steadily this way."),
                       P("activation", "choice", "relu", choices=["relu", "gelu", "gelu_tanh"],
                         help="The bend inside the feed-forward part. BERT-style models use gelu, GPT-2 uses gelu_tanh "
                              "(almost the same curve, computed a faster way).")],
               make=_transformer))


def _positions(p: dict, s: list[Shape]):
    positive(p, "max_len")
    need_rank(s[0], (2,), "a sequence [length, dim]")
    ml = int(p["max_len"])
    if s[0][0] > ml:
        raise BrickError(f"Sequence length {s[0][0]} is longer than max length {ml}.")
    return M.LearnedPositions(ml, s[0][1]), call("LearnedPositions", ml, s[0][1])


register(Brick("PositionalEmbedding", "Positions", "Sequence",
               "Adds a learned vector per position so attention layers know word order.",
               params=[P("max_len", "int", 512, "Max length", min=1)], make=_positions, helper="LearnedPositions"))


def _class_token(p: dict, s: list[Shape]):
    need_rank(s[0], (2,), "a sequence [length, dim]")
    return M.ClassToken(s[0][1]), call("ClassToken", s[0][1])


register(Brick("ClassToken", "Class token", "Sequence",
               "Adds one extra learned position at the start: [N, dim] → [N+1, dim]. Attention gathers what the whole "
               "input means into it, and the answer is read from there (Sequence Pool 'first').",
               make=_class_token, helper="ClassToken"))


def _seqpool_expr(v: list[str], p: dict) -> str:
    mode = p.get("mode")
    return f"{v[0]}.amax(dim=1)" if mode == "max" else f"{v[0]}[:, 0]" if mode == "first" else f"{v[0]}.mean(dim=1)"


def _seqpool(p: dict, s: list[Shape]):
    need_rank(s[0], (2,), "a sequence [length, features]")
    mode = p.get("mode", "mean")
    return M.SequencePool(mode), None


register(Brick("SequencePool", "Sequence Pool", "Sequence",
               "Collapses a sequence into one vector by averaging (or max) over its steps: [seq, dim] → [dim].",
               params=[P("mode", "choice", "mean", choices=["mean", "max", "first"],
                         help="'first' keeps only the first position. BERT-style models put a special [CLS] token there "
                              "and learn to gather what the whole sentence means into it.")],
               make=_seqpool, expr=_seqpool_expr))


CATEGORY_ORDER = ["Data", "Dense", "Convolution", "Pooling", "Activation", "Normalization", "Shape", "Merge", "Sequence"]


def catalog() -> dict:
    return {
        "categories": CATEGORY_ORDER,
        "bricks": [b.public() for b in REGISTRY.values()],
    }
