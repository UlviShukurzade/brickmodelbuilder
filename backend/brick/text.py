"""Text corpora for language models: two built-in ones that work offline, plus uploaded .txt files.

Models read text one character at a time (each distinct character is one token), so no
tokenizer library or download is needed.
"""

from __future__ import annotations

import random
import sysconfig
from collections import Counter
from pathlib import Path

MAX_VOCAB = 256          # very rare characters beyond this share one "unknown" token
UNKNOWN = "�"


# ---------------------------------------------------------------- Tiny Stories (generated)
NAMES = ["Mia", "Leo", "Sam", "Lily", "Max", "Zoe", "Ben", "Ava", "Tom", "Ella", "Finn", "Ruby", "Jack", "Nora", "Oscar", "Ivy"]
ANIMALS = ["cat", "dog", "fox", "bunny", "bear", "owl", "duck", "mouse", "frog", "bird", "turtle", "pig"]
ADJ = ["little", "small", "happy", "brave", "shy", "kind", "curious", "silly", "sleepy", "tiny"]
PLACES = ["a big forest", "a small town", "a green field", "a quiet village", "a sunny farm", "a house by the sea",
          "a tall tree", "a cozy cave", "a busy city", "a garden full of flowers"]
THINGS = ["ball", "kite", "box", "hat", "key", "shell", "book", "drum", "cup", "map", "stone", "feather", "boat", "flower"]
COLORS = ["red", "blue", "yellow", "green", "shiny", "golden", "big", "soft", "old", "pretty"]
SPOTS = ["under a rock", "in the grass", "near the river", "behind the house", "in the sand", "on the path",
         "inside an old tree", "next to the pond"]
FEEL = ["happy", "excited", "surprised", "proud", "glad"]
SAD = ["sad", "worried", "scared", "upset", "lonely"]
PLAY = ["played all day", "danced in the sun", "ran in circles", "laughed and sang", "jumped up and down", "played until dark"]
FOOD = ["an apple", "some cake", "a cookie", "some soup", "a big carrot", "some bread", "a pear", "some berries"]
WEATHER = ["The sun was warm.", "It was a windy day.", "It started to rain.", "The sky was blue.", "Snow fell softly."]


def _story(r: random.Random) -> str:
    name, friend = r.sample(NAMES, 2)
    animal, fanimal = r.choice(ANIMALS), r.choice(ANIMALS)
    adj, thing, color = r.choice(ADJ), r.choice(THINGS), r.choice(COLORS)
    opening = r.choice([
        f"Once upon a time, there was a {adj} {animal} named {name}.",
        f"Once upon a time, in {r.choice(PLACES)}, there lived a {adj} {animal} called {name}.",
        f"One day, a {adj} {animal} named {name} woke up early.",
        f"There was once a {animal} named {name} who loved to play.",
    ])
    s = [opening]
    if r.random() < 0.6:
        s.append(f"{name} lived in {r.choice(PLACES)}.")
    if r.random() < 0.4:
        s.append(r.choice(WEATHER))
    kind = r.randrange(4)
    if kind == 0:  # finds something, shares it
        s += [f"One day, {name} found a {color} {thing} {r.choice(SPOTS)}.",
              f"{name} was very {r.choice(FEEL)}.",
              f"{name} showed the {thing} to a {fanimal} named {friend}.",
              r.choice([f"\"Can I play too?\" asked {friend}.", f"\"Wow, it is so {color}!\" said {friend}."]),
              f"\"Yes, let's share it,\" said {name}.",
              f"So {name} and {friend} {r.choice(PLAY)}."]
        s.append(r.choice(["They became best friends.", "It was the best day ever.", "Sharing made them both happy."]))
    elif kind == 1:  # loses something, friend helps
        s += [f"{name} had a {color} {thing}. It was {name}'s favorite.",
              f"One day, the {thing} was gone. {name} felt {r.choice(SAD)}.",
              f"{name} looked {r.choice(SPOTS)}, but it was not there.",
              f"Then {friend} the {fanimal} came by. \"Why are you {r.choice(SAD)}?\" asked {friend}.",
              f"\"I lost my {thing},\" said {name}.",
              f"\"I will help you,\" said {friend}. They looked {r.choice(SPOTS)}.",
              f"At last, they found the {thing}! {name} said, \"Thank you, {friend}!\""]
        s.append(r.choice(["Friends always help each other.", f"{name} was {r.choice(FEEL)} again.", "They hugged and went home."]))
    elif kind == 2:  # hungry, shares food
        food = r.choice(FOOD)
        s += [f"{name} was very hungry. {name} wanted to eat {food}.",
              f"On the way home, {name} met {friend} the {fanimal}. {friend} was hungry too.",
              f"{name} thought for a moment. Then {name} gave half of the food to {friend}.",
              f"\"Thank you!\" said {friend} with a big smile.",
              f"They sat {r.choice(SPOTS)} and ate together."]
        s.append(r.choice(["The food tasted even better with a friend.", "It was a happy day.", "Sharing is caring."]))
    else:  # scared, then brave
        s += [f"One night, {name} heard a loud noise. {name} felt {r.choice(['scared', 'worried'])}.",
              f"\"What is that?\" said {name}. {name} wanted to hide.",
              f"But {name} was brave. {name} went to look {r.choice(SPOTS)}.",
              f"It was only {friend} the {fanimal}, playing with a {thing}!",
              f"{name} laughed. \"You scared me!\" said {name}.",
              f"Then they {r.choice(PLAY)}."]
        s.append(r.choice(["Being brave was not so hard after all.", f"{name} was not scared anymore.", "The end."]))
    return " ".join(s)


def make_stories(n_chars: int = 600_000, seed: int = 7) -> str:
    r = random.Random(seed)
    out, total = [], 0
    while total < n_chars:
        st = _story(r)
        out.append(st)
        total += len(st) + 2
    return "\n\n".join(out) + "\n"


# ---------------------------------------------------------------- Python code (from this machine's standard library)
PY_MODULES = ["textwrap", "string", "heapq", "bisect", "random", "statistics", "fractions", "colorsys", "calendar",
              "shlex", "glob", "fnmatch", "queue", "functools", "dataclasses", "enum", "csv", "json/encoder",
              "json/decoder", "json/__init__", "difflib", "pprint", "copy", "abc", "contextlib", "keyword", "numbers",
              "operator", "reprlib", "graphlib", "sched", "cmd", "base64", "zipapp", "ipaddress", "argparse"]


def gather_python(limit: int = 900_000) -> str:
    root = Path(sysconfig.get_paths()["stdlib"])
    parts, total = [], 0
    for m in PY_MODULES:
        f = root / f"{m}.py"
        if not f.exists():
            continue
        try:
            src = f.read_text(encoding="utf-8")
        except Exception:
            continue
        lines = [ln.replace("\t", "    ").rstrip() for ln in src.splitlines() if ln.isascii()]
        chunk = "\n".join(lines).strip() + "\n\n\n"
        parts.append(chunk)
        total += len(chunk)
        if total >= limit:
            break
    return "".join(parts)


# ---------------------------------------------------------------- vocab
def clean(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")


def build_vocab(text: str) -> list[str]:
    counts = Counter(text)
    if len(counts) <= MAX_VOCAB:
        return sorted(counts)
    keep = [c for c, _ in counts.most_common(MAX_VOCAB - 1)]
    return sorted(keep) + [UNKNOWN]


def default_prompt(text: str) -> str:
    """A natural way to start generating: the opening words of the text."""
    head = text.lstrip()[:40]
    cut = head.rfind(" ", 0, 24)
    return head[:cut] if cut > 4 else head[:16]
