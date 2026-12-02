"""Turn raw inputs (numbers, table rows, images, text) into model-ready tensors, and model
outputs back into readable predictions (or generated text).

Self-contained on purpose (numpy, Pillow, torch only): deploy bundles ship a copy of
this file, so a deployed model preprocesses inputs exactly like it did in training.
"""

from __future__ import annotations

import base64
import io
import math

import numpy as np
import torch


def _as_list(inputs):
    """Accept a single example or a list of examples."""
    if isinstance(inputs, dict):
        return [inputs], True
    if isinstance(inputs, (list, tuple)) and inputs and not isinstance(inputs[0], (list, tuple, dict, str)):
        return [inputs], True
    if isinstance(inputs, str):
        return [inputs], True
    return list(inputs), False


def load_image(data):
    """bytes, a base64 string, or a data: URL -> PIL image."""
    from PIL import Image

    if isinstance(data, str):
        if data.startswith("data:"):
            data = data.split(",", 1)[1]
        data = base64.b64decode(data)
    return Image.open(io.BytesIO(data))


def image_to_array(img, spec):
    """PIL image -> uint8 array [C, H, W] using the spec's channels and size."""
    from PIL import Image

    channels = spec["channels"]
    h, w = spec["size"]
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        # flatten transparency onto the background colour the model was trained with
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255) if spec.get("background") == "black" else (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img.convert("RGBA"))
    img = img.convert("L" if channels == 1 else "RGB").resize((w, h), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.uint8)
    if channels == 1:
        arr = arr[None, :, :]
    else:
        arr = arr.transpose(2, 0, 1)
    return arr


def normalize_images(x: torch.Tensor, spec) -> torch.Tensor:
    """uint8 [N, C, H, W] -> normalized float."""
    mean = torch.tensor(spec["mean"], dtype=torch.float32, device=x.device).view(1, -1, 1, 1)
    std = torch.tensor(spec["std"], dtype=torch.float32, device=x.device).view(1, -1, 1, 1)
    return (x.float() / 255.0 - mean) / std


def prepare(inputs, spec):
    """Raw request payload -> (tensor batch, was_single)."""
    kind = spec["kind"]
    if kind == "image":
        items, single = _as_list(inputs) if not isinstance(inputs, (bytes, bytearray)) else ([inputs], True)
        arrs = [image_to_array(load_image(i) if not hasattr(i, "convert") else i, spec) for i in items]
        x = torch.from_numpy(np.stack(arrs))
        return normalize_images(x, spec), single

    if kind == "tabular":
        rows, single = _as_list(inputs)
        feats = []
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Each example must be an object of column -> value, e.g. " +
                                 str({c: "..." for c in list(spec["numeric"])[:2] + list(spec["categorical"])[:1]}))
            vec = []
            for col, (mean, std) in spec["numeric"].items():
                v = row.get(col)
                try:
                    v = float(v)
                    if math.isnan(v):
                        raise ValueError
                except (TypeError, ValueError):
                    v = mean  # missing -> training mean
                vec.append((v - mean) / std)
            for col, cats in spec["categorical"].items():
                v = str(row.get(col, ""))
                vec.extend(1.0 if v == c else 0.0 for c in cats)
            feats.append(vec)
        return torch.tensor(feats, dtype=torch.float32), single

    if kind == "tokens":
        rows, single = _as_list(inputs)
        return torch.tensor(rows, dtype=torch.long), single

    # "vector": plain numbers of a fixed shape, standardized with training statistics
    rows, single = _as_list(inputs)
    x = torch.tensor(np.asarray(rows, dtype=np.float32))
    shape = tuple(spec["shape"])
    if tuple(x.shape[1:]) != shape:
        x = x.reshape(x.shape[0], *shape)
    if spec.get("mean") is not None:
        mean = torch.tensor(spec["mean"], dtype=torch.float32)
        std = torch.tensor(spec["std"], dtype=torch.float32)
        x = (x - mean) / std
    return x, single


# ---------------------------------------------------------------- text (language models)
def encode(text: str, spec) -> list[int]:
    stoi = {c: i for i, c in enumerate(spec["vocab"])}
    unknown = spec.get("unknown")
    return [stoi[c] if c in stoi else unknown for c in text if c in stoi or unknown is not None]


def decode(ids, spec) -> str:
    vocab = spec["vocab"]
    return "".join(vocab[i] for i in ids)


@torch.no_grad()
def generate(model, spec, prompt: str = "", max_new_tokens: int = 200, temperature: float = 0.8, top_k: int = 0,
             generator=None) -> str:
    """Write text one character at a time: predict the next character, append it, repeat.

    The model always sees a full window of `context` characters. Shorter text is padded on the
    right; with causal attention the padding can't influence earlier positions, so we read the
    prediction at the last real character."""
    ctx = int(spec["context"])
    vocab = spec["vocab"]
    pad = vocab.index(" ") if " " in vocab else 0
    ids = encode(prompt, spec) or [vocab.index("\n") if "\n" in vocab else pad]
    device = next((p.device for p in model.parameters()), torch.device("cpu"))
    x = torch.full((1, ctx), pad, dtype=torch.long, device=device)
    out: list[int] = []
    for _ in range(max(0, int(max_new_tokens))):
        window = (ids + out)[-ctx:]
        x.fill_(pad)
        x[0, : len(window)] = torch.tensor(window, dtype=torch.long, device=device)
        logits = model(x)[0, len(window) - 1].float().cpu()
        if temperature <= 0:
            nxt = int(logits.argmax())
        else:
            logits = logits / temperature
            if top_k and top_k < logits.shape[-1]:
                cutoff = logits.topk(int(top_k)).values[-1]
                logits[logits < cutoff] = -float("inf")
            nxt = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=generator))
        out.append(nxt)
    return decode(out, spec)


def complete(model, inputs, spec) -> tuple[list[dict], bool]:
    """Request payload -> generated text. Each example is a prompt string, or an object like
    {"prompt": "Once upon", "max_new_tokens": 200, "temperature": 0.8, "top_k": 0}."""
    items, single = _as_list(inputs)
    results = []
    for it in items:
        o = it if isinstance(it, dict) else {"prompt": it}
        prompt = str(o.get("prompt") or "")
        n = max(1, min(1000, int(o.get("max_new_tokens", 200))))
        temp = max(0.0, min(2.0, float(o.get("temperature", 0.8))))
        text = generate(model, spec, prompt, n, temp, int(o.get("top_k", 0) or 0))
        results.append({"prompt": prompt, "completion": text, "text": prompt + text})
    return results, single


def postprocess(out: torch.Tensor, spec, top_k: int = 5):
    task = spec.get("task", "classification")
    out = out.detach().float().cpu()
    results = []
    if task == "classification":
        probs = torch.softmax(out, dim=-1)
        names = spec.get("class_names") or [str(i) for i in range(out.shape[-1])]
        for p in probs:
            k = min(top_k, p.shape[-1])
            conf, idx = p.topk(k)
            results.append({
                "label": names[int(idx[0])],
                "class_index": int(idx[0]),
                "confidence": round(float(conf[0]), 5),
                "top": [{"label": names[int(i)], "probability": round(float(c), 5)} for c, i in zip(conf, idx)],
            })
    else:
        mean = spec.get("target_mean")
        std = spec.get("target_std")
        vals = out
        if mean is not None:
            vals = out * torch.tensor(std) + torch.tensor(mean)
        for v in vals:
            flat = v.reshape(-1).tolist()
            results.append({"value": flat[0] if len(flat) == 1 else flat})
    return results
