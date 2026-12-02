# Brick

Build, train and deploy neural networks visually, without writing any PyTorch code.

Snap layers ("bricks") together on a canvas: classifiers, CNNs, LSTMs, or a tiny GPT that writes text. Brick works out every tensor shape as you go
and flags the exact brick that's wired wrong. While you build, a real example from your dataset flows through the model, and every brick shows
what it did to it, so you can see what a model is doing instead of treating it as a black box. Pick a dataset, press **Train** and watch the
loss curves live. When the model is trained, deploy it as a REST API with one click or
download it as plain PyTorch code, ONNX, TorchScript or a ready-to-run Docker bundle.

## Quick start

Requires Python 3.10+, [uv](https://docs.astral.sh/uv/) and Node 18+.

```bash
./start.sh
```

Then open http://127.0.0.1:8000. The first run builds the editor and installs PyTorch.

### Development (hot reload)

```bash
cd backend && uv run uvicorn brick.server:app --reload --port 8000
cd frontend && npm install && npm run dev       # http://localhost:5173, proxies /api to :8000
cd backend && uv run pytest                     # end-to-end tests: build → train → deploy → export
```

## What's in the box

| Step | What you get |
|---|---|
| **Build** | Drag-and-drop canvas with 29 layer bricks (Linear, Conv, Pooling, BatchNorm, Dropout, LSTM/GRU, Self-Attention, Transformer with a causal/GPT switch, Add/Concat for skip connections…). Live shape inference, inline errors with fixes, undo/redo, "View as PyTorch". Templates include a Digit transformer and a Tiny GPT. |
| **Understand** | *Data flow*: one real example (a digit, a table row, a piece of text you can type) runs through the model as you edit it, and each brick shows its output: feature maps, sequences, numbers, attention maps (with Causal on you can see that no position looks ahead), and the final guess against chance. Weights are random until you train, but stable per brick, so a change you make shows only its own effect. Click a brick for a plain-English card: what it does, why you'd use it, what it does to your data, the data going in and coming out, and what to look for. |
| **Watch it learn** | Press play on the Build tab and the model trains right there, a few steps at a time, while every brick's picture updates: feature maps sharpen, attention finds its pattern, the guess gets right. A curve shows how often it's right on examples it never trains on. For 2-D data (Spirals, Moons, Circles) every brick is drawn over the whole plane: watch the first Linear draw straight lines, ReLU fold them, the next layers bend them into curves, and the Output paint the answer around the data. Edit a brick and it starts learning again. |
| **Look inside** | *What it learned*: first-layer conv filters and per-pixel weights as little pictures, and a map of the embedding table where similar characters drift together. *Why this guess?*: the pixels, characters, fields or time steps that pushed the model toward its answer (integrated gradients). *Where it's wrong*: the held-out examples it still gets wrong, most confident first; click one to follow it through the bricks. |
| **Race two versions** | Pin your model as A, change something (remove a ReLU, shrink a layer), and both learn side by side from the same starting weights on the same batches, with two curves, a plain-words list of what differs, and (for 2-D data) both guess maps. "Go back to A" restores A with what it learned. |
| **Train** | Built-in datasets (Spirals, Moons, Circles, Sine forecasting, MNIST, Fashion-MNIST, CIFAR-10, Tiny Stories, Python Code), or upload your own CSV (any column → classification/regression), a `.txt` file (teach a language model to write like it) or a zip of image folders. Adam/AdamW/SGD, LR schedules, augmentation, and Apple GPU (MPS), CUDA or CPU. Live loss/accuracy charts, decision boundary, confusion matrix, sample predictions, and for language models perplexity plus the text it writes after each epoch. |
| **Deploy** | One-click REST endpoint with a playground (draw digits, fill a form, type a prompt and let the model write, …) and cURL/Python/JS snippets. Exports: deploy bundle (FastAPI + Dockerfile), PyTorch `.py` + weights, ONNX, TorchScript. |

## How it works

```
frontend/  React + React Flow editor (Vite, TypeScript)
backend/   FastAPI + PyTorch
  brick/layers.py      the brick registry: params, how to build each torch module, how to print it as code
  brick/graph.py       graph JSON → nn.Module, with shape inference (on the "meta" device: instant, no memory)
  brick/preview.py     the data flow: runs one example through the model and summarizes each brick's output (and, for 2-D data, the
                       whole plane), plus what each brick learned and why the model made its guess
  brick/live.py        watch it learn: keeps a model training in the editor, a few steps per request; mistakes and races
  brick/codegen.py     graph → readable standalone PyTorch code (same parameter names as the trained weights)
  brick/datasets.py    built-in + uploaded datasets, preprocessing specs
  brick/text.py        text corpora for language models (character-level, works offline)
  brick/trainer.py     background training runs with live metrics
  brick/preprocess.py  input preprocessing and text generation, shared by training, the API and exported bundles
  brick/deploy.py      prediction endpoints and exports
data/      your projects, runs, trained models and uploads (created on first run; override with BRICK_DATA)
```

A model is plain JSON (`{nodes, edges}`), so projects are easy to version, diff and share.

## License

[MIT](LICENSE)
