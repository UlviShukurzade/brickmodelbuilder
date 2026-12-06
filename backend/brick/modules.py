"""Small nn.Module helpers used by bricks that have no direct torch.nn equivalent.

Everything in this file must stay self-contained (only torch imports): the code
generator copies these class definitions verbatim into exported model files.
"""

import torch
from torch import nn


class Add(nn.Module):
    def forward(self, *xs):
        out = xs[0]
        for x in xs[1:]:
            out = out + x
        return out


class Multiply(nn.Module):
    def forward(self, *xs):
        out = xs[0]
        for x in xs[1:]:
            out = out * x
        return out


class Concat(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, *xs):
        return torch.cat(xs, dim=self.dim)


class Reshape(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = tuple(shape)

    def forward(self, x):
        return x.reshape(x.shape[0], *self.shape)


class SequencePool(nn.Module):
    """Reduce a [batch, seq, features] tensor over the sequence axis."""

    def __init__(self, mode: str = "mean"):
        super().__init__()
        self.mode = mode

    def forward(self, x):
        if self.mode == "max":
            return x.amax(dim=1)
        if self.mode == "first":
            return x[:, 0]
        return x.mean(dim=1)


class RNNBlock(nn.Module):
    """LSTM/GRU that returns a plain tensor: the last step, or the whole sequence."""

    def __init__(self, kind, input_size, hidden_size, num_layers=1, bidirectional=False, return_sequence=False):
        super().__init__()
        cls = nn.LSTM if kind == "LSTM" else nn.GRU
        self.rnn = cls(input_size, hidden_size, num_layers=num_layers, batch_first=True, bidirectional=bidirectional)
        self.return_sequence = return_sequence

    def forward(self, x):
        out, _ = self.rnn(x)
        if self.return_sequence:
            return out
        return out[:, -1, :]


def causal_mask(n, device):
    """[n, n] boolean mask that hides every later position (True = not allowed to look)."""
    return torch.ones(n, n, dtype=torch.bool, device=device).triu(1)


class SelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0, causal=False):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.causal = causal

    def forward(self, x):
        mask = causal_mask(x.shape[1], x.device) if self.causal else None
        out, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
        return out


class CausalTransformerLayer(nn.TransformerEncoderLayer):
    """A transformer block where each position only sees itself and earlier positions (GPT-style)."""

    def forward(self, x):
        return super().forward(x, src_mask=causal_mask(x.shape[1], x.device))


class ToSequence(nn.Module):
    """[batch, maps, height, width] -> [batch, height*width, maps]: every spot becomes one position."""

    def forward(self, x):
        return x.flatten(2).transpose(1, 2)


class ClassToken(nn.Module):
    """Puts one learned vector in front of the sequence: [batch, n, dim] -> [batch, n + 1, dim]."""

    def __init__(self, dim):
        super().__init__()
        self.token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.token, std=0.02)

    def forward(self, x):
        return torch.cat([self.token.expand(x.shape[0], -1, -1), x], dim=1)


class Formula(nn.Module):
    """A custom activation written as a formula: it holds the numbers a and b the formula learns
    (the formula itself is written out in forward)."""

    def __init__(self, a=None, b=None):
        super().__init__()
        if a is not None:
            self.a = nn.Parameter(torch.tensor(float(a)))
        if b is not None:
            self.b = nn.Parameter(torch.tensor(float(b)))


def gelu_tanh(x):
    """GELU computed with the tanh shortcut, as GPT-2 does."""
    return nn.functional.gelu(x, approximate="tanh")


class TransformerLayer(nn.TransformerEncoderLayer):
    """A transformer block with the options pretrained models need: causal (GPT-style), Layer Norm
    first (GPT-2) and the GELU activation (BERT-style models use "gelu", GPT-2 "gelu_tanh")."""

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, causal=False, norm_first=False, activation="relu"):
        act = gelu_tanh if activation == "gelu_tanh" else activation
        super().__init__(d_model, nhead, dim_feedforward=dim_feedforward, dropout=dropout, activation=act,
                         batch_first=True, norm_first=norm_first)
        self.causal = causal

    def forward(self, x):
        return super().forward(x, src_mask=causal_mask(x.shape[1], x.device) if self.causal else None)


class LearnedPositions(nn.Module):
    """Adds a learned position vector to every step of a [batch, seq, dim] tensor."""

    def __init__(self, max_len, dim):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, x):
        return x + self.pos[:, : x.shape[1], :]


HELPERS = [Add, Multiply, Concat, Reshape, SequencePool, RNNBlock, SelfAttention, CausalTransformerLayer, TransformerLayer,
           LearnedPositions, ToSequence, ClassToken, Formula]

# helper classes that call module-level functions, so exported code must include those too
NEEDS = {"SelfAttention": ["causal_mask"], "CausalTransformerLayer": ["causal_mask"],
         "TransformerLayer": ["causal_mask", "gelu_tanh"]}
