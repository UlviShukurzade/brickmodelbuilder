"""Activations written as a formula, like x * sigmoid(x) or max(x, a*x).

A small parser reads the formula: numbers, x (the number coming in), a and b (numbers the model
learns), pi and e, + - * / ^, parentheses and a short list of functions. Anything else is
refused with a plain message. Nothing typed is ever run as Python code: the formula becomes a
tree, the tree is evaluated with torch functions, and exported code is written from the tree.
"""

from __future__ import annotations

import math
import re

import torch
from torch import nn

FUNCS1 = {
    "abs": (torch.abs, "torch.abs"), "exp": (torch.exp, "torch.exp"), "log": (torch.log, "torch.log"),
    "sqrt": (torch.sqrt, "torch.sqrt"), "sin": (torch.sin, "torch.sin"), "cos": (torch.cos, "torch.cos"),
    "tanh": (torch.tanh, "torch.tanh"), "sigmoid": (torch.sigmoid, "torch.sigmoid"), "relu": (torch.relu, "torch.relu"),
    "softplus": (nn.functional.softplus, "nn.functional.softplus"), "gelu": (nn.functional.gelu, "nn.functional.gelu"),
}
FUNCS2 = ("max", "min")
NAMES = {"x", "a", "b", "pi", "e"}
LEARNED = ("a", "b")
MAX_LEN = 200


class FormulaError(ValueError):
    """The formula can't be read: the message says what to change."""


# ---------------------------------------------------------------- reading
TOKEN = re.compile(r"\s*(?:(\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)|([A-Za-z_]\w*)|(\*\*|[-+*/^(),]))")


def _tokens(text: str) -> list[tuple[str, str]]:
    out, pos = [], 0
    text = text.strip()
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise FormulaError(f"I can't read '{text[pos:pos + 8].strip()}'. Use numbers, x, a, b, + - * / ^, "
                               f"parentheses and functions like sigmoid(x).")
        num, name, op = m.groups()
        out.append(("num", num) if num else ("name", name) if name else ("op", "^" if op == "**" else op))
        pos = m.end()
    return out


def parse(text: str) -> tuple:
    """Formula -> tree of tuples: ("num", v), ("var", name), ("neg", t), ("bin", op, l, r),
    ("f1", name, t), ("f2", name, l, r)."""
    text = (text or "").strip()
    if not text:
        raise FormulaError("Type a formula in x, for example x * sigmoid(x).")
    if len(text) > MAX_LEN:
        raise FormulaError(f"Keep the formula under {MAX_LEN} characters.")
    toks = _tokens(text)
    i = 0

    def peek(kind=None, val=None):
        if i >= len(toks):
            return None
        t = toks[i]
        return t if (kind is None or t[0] == kind) and (val is None or t[1] == val) else None

    def take(kind=None, val=None, what=""):
        nonlocal i
        t = peek(kind, val)
        if t is None:
            got = toks[i][1] if i < len(toks) else "the end"
            raise FormulaError(f"Expected {what or val} but found '{got}'.")
        i += 1
        return t

    def expr():
        node = term()
        while peek("op", "+") or peek("op", "-"):
            op = take()[1]
            node = ("bin", op, node, term())
        return node

    def term():
        node = unary()
        while peek("op", "*") or peek("op", "/"):
            op = take()[1]
            node = ("bin", op, node, unary())
        return node

    def unary():
        if peek("op", "-"):
            take()
            return ("neg", unary())
        if peek("op", "+"):
            take()
            return unary()
        return power()

    def power():
        node = atom()
        if peek("op", "^"):
            take()
            return ("bin", "^", node, unary())  # 2^-x and x^2^3 read right to left, as in math
        return node

    def atom():
        t = peek()
        if t is None:
            raise FormulaError("The formula ends too early.")
        if t[0] == "num":
            take()
            return ("num", float(t[1]))
        if t[0] == "op" and t[1] == "(":
            take()
            node = expr()
            take("op", ")", "')'")
            return node
        if t[0] == "name":
            take()
            name = t[1]
            if peek("op", "("):
                take()
                if name in FUNCS1:
                    arg = expr()
                    take("op", ")", "')'")
                    return ("f1", name, arg)
                if name in FUNCS2:
                    left = expr()
                    take("op", ",", f"',' between the two things {name}() compares")
                    right = expr()
                    take("op", ")", "')'")
                    return ("f2", name, left, right)
                raise FormulaError(f"'{name}' isn't a function I know. Try one of: {', '.join(list(FUNCS1) + list(FUNCS2))}.")
            if name in ("pi", "e"):
                return ("num", math.pi if name == "pi" else math.e)
            if name in NAMES:
                return ("var", name)
            raise FormulaError(f"'{name}' means nothing here. Use x for the number coming in, and a or b for numbers the "
                               f"model learns.")
        raise FormulaError(f"Unexpected '{t[1]}'.")

    node = expr()
    if i < len(toks):
        t = toks[i]
        if t[0] in ("num", "name") or t[1] == "(":
            raise FormulaError(f"Write * between things that multiply, like 2*x or a*x (found '{t[1]}').")
        raise FormulaError(f"Unexpected '{t[1]}' after the end of the formula.")
    return node


def uses(node: tuple) -> set[str]:
    kind = node[0]
    if kind == "var":
        return {node[1]}
    if kind == "num":
        return set()
    return set().union(*(uses(c) for c in node[1:] if isinstance(c, tuple)))


# ---------------------------------------------------------------- computing
def evaluate(node: tuple, env: dict):
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "var":
        return env[node[1]]
    if kind == "neg":
        return -evaluate(node[1], env)
    if kind == "bin":
        a, b = evaluate(node[2], env), evaluate(node[3], env)
        op = node[1]
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            return a / b if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor) else (a / b if b else math.inf)
        return torch.pow(a, b) if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor) else _pow(a, b)
    if kind == "f1":
        v = evaluate(node[2], env)
        fn = FUNCS1[node[1]][0]
        return fn(v if isinstance(v, torch.Tensor) else torch.tensor(float(v)))
    a, b = evaluate(node[2], env), evaluate(node[3], env)
    pick = torch.maximum if node[1] == "max" else torch.minimum
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return pick(a, b)
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        t, c = (a, b) if isinstance(a, torch.Tensor) else (b, a)
        return torch.clamp(t, min=c) if node[1] == "max" else torch.clamp(t, max=c)
    return max(a, b) if node[1] == "max" else min(a, b)


def _pow(a: float, b: float) -> float:
    try:
        return float(a ** b) if not (a < 0 and b != int(b)) else math.nan
    except (OverflowError, ZeroDivisionError):
        return math.inf


PREC = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 4}


def code(node: tuple, names: dict[str, str]) -> str:
    """The formula as Python (torch) code, written from the tree. `names` says what to write for x, a and b."""
    def go(n, parent: int = 0, right: bool = False) -> str:
        kind = n[0]
        if kind == "num":
            return repr(n[1])
        if kind == "var":
            return names[n[1]]
        if kind == "neg":
            return f"-{go(n[1], 3)}"
        if kind == "bin":
            p = PREC[n[1]]
            s = f"{go(n[2], p)} {'**' if n[1] == '^' else n[1]} {go(n[3], p, True)}"
            return f"({s})" if p < parent or (p == parent and (right or n[1] == "^")) else s
        if kind == "f1":
            arg = go(n[2])
            if not uses(n[2]) & {"x", "a", "b"}:
                arg = f"torch.tensor({arg})"
            return f"{FUNCS1[n[1]][1]}({arg})"
        a, b = go(n[2]), go(n[3])
        dyn_a, dyn_b = bool(uses(n[2])), bool(uses(n[3]))
        if dyn_a and dyn_b:
            return f"torch.{'maximum' if n[1] == 'max' else 'minimum'}({a}, {b})"
        if dyn_a or dyn_b:
            t, c = (a, b) if dyn_a else (b, a)
            return f"torch.clamp({t}, {'min' if n[1] == 'max' else 'max'}={c})"
        return f"{n[1]}({a}, {b})"

    return go(node)


def check(node: tuple, a: float = 1.0, b: float = 1.0) -> None:
    """The formula must give a number, with a slope, for every x from -6 to 6 (or training breaks)."""
    # exactly 0 too: after a ReLU many numbers are exactly 0
    xs = torch.cat([torch.linspace(-6, 6, 481, device="cpu"), torch.tensor([0.0, 1e-6, -1e-6], device="cpu")]).requires_grad_(True)
    env = {"x": xs, "a": torch.tensor(float(a), device="cpu"), "b": torch.tensor(float(b), device="cpu")}
    with torch.enable_grad():
        y = evaluate(node, env)
        if not isinstance(y, torch.Tensor) or y.shape != xs.shape:
            y = xs * 0 + y
        bad = ~torch.isfinite(y.detach())
        if bad.any():
            raise FormulaError(f"At x = {float(xs.detach()[bad][0]):g} the formula gives no number (like log of a negative number, or "
                               f"dividing by 0). Wrap it, for example log(abs(x) + 1).")
        (g,) = torch.autograd.grad(y.sum(), xs, allow_unused=True)
    if g is not None and not torch.isfinite(g).all():
        at = float(xs.detach()[~torch.isfinite(g)][0])
        raise FormulaError(f"At x = {at:g} the curve is infinitely steep, so learning would break there. Smooth it, for "
                           f"example sqrt(x^2 + 0.01) instead of sqrt(abs(x)).")


class FormulaModule(nn.Module):
    """Runs a formula on every number on its own. a and b, when the formula uses them, are learned."""

    def __init__(self, formula: str, a: float | None = None, b: float | None = None):
        super().__init__()
        self.formula = formula
        self.tree = parse(formula)
        if a is not None:
            self.a = nn.Parameter(torch.tensor(float(a)))
        if b is not None:
            self.b = nn.Parameter(torch.tensor(float(b)))

    def forward(self, x):
        env = {"x": x}
        for k in LEARNED:
            if hasattr(self, k):
                env[k] = getattr(self, k)
        y = evaluate(self.tree, env)
        return y if isinstance(y, torch.Tensor) and y.shape == x.shape else x * 0 + y

    def extra_repr(self) -> str:
        return repr(self.formula)
