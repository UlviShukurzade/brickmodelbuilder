<img alt="Brick Model Builder: build, train and deploy neural networks visually, and watch what every layer learns" src="docs/brand/banner.svg" width="100%">

[![tests](https://github.com/UlviShukurzade/brickmodelbuilder/actions/workflows/tests.yml/badge.svg)](https://github.com/UlviShukurzade/brickmodelbuilder/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Build, train and deploy neural networks visually, without writing any PyTorch code.

Snap layers ("bricks") together on a canvas: classifiers, CNNs, LSTMs, or a tiny GPT that writes text. Brick works out every tensor shape as you go
and flags the exact brick that's wired wrong. While you build, a real example from your dataset flows through the model, and every brick shows
what it did to it, so you can see what a model is doing instead of treating it as a black box. You can even follow one learning step
backwards through every brick. Pick a dataset, press **Train** and watch the loss curves live. When the model is trained, deploy it as a
REST API with one click or download it as plain PyTorch code, ONNX, TorchScript or a ready-to-run Docker bundle.

You can also open a model someone else trained: download it from Hugging Face and it appears as bricks, with everything it learned, so
you can look inside it and teach it something new.

![A spiral classifier learning live in Brick, from random weights to 97% right in 375 steps](docs/images/demo.gif)

*A spiral classifier learning live, from random weights to 97% right in 375 steps (sped up about 3×). Every layer is drawn over
the whole input plane, and on the right the Output paints its guess around the data.*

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

## A quick tour

**Watch it learn.** Press play on the Build tab and the model trains right there. For 2-D data every layer is drawn over the whole
plane: the first Linear draws straight lines, ReLU folds them, the next layers bend them into curves, and the Output paints its
guess around the data. Here: the spiral it found, 99% right on examples it never trained on.

![A trained spiral classifier: every layer drawn over the whole input plane, and the Output's guess map around the data](docs/images/watch-it-learn.jpg)

**Race two versions.** Pin your model as A, change something, and watch both learn from the same start on the same batches.
Here B has no ReLU, so it can only cut the plane with straight lines: 42% against A's 99%.

![Racing a spiral classifier with and without ReLU](docs/images/race.jpg)

**What it learned.** The digit model's first layer after 164 steps (already 99% right): 32 little filters, and below them what they
make of your example.

![The learned 3×3 filters of the first Conv 2D layer, with the feature maps they produce for one digit](docs/images/what-it-learned.jpg)

**Why this guess?** The Output shows which pixels pushed the model toward its answer (orange) and which pushed against it (blue).
Here it reads a 9 as an 8: the orange pixels along its curled tail pushed it there.

![A digit the model gets wrong, with the pixels that pushed it toward its guess highlighted](docs/images/why-this-guess.jpg)

**Where it's wrong.** The examples it still gets wrong, most confident mistakes first. Click one to follow it through every layer.

![The Overview listing the three held-out digits the model still gets wrong, most confident first](docs/images/where-its-wrong.jpg)

**One step, slowly.** Follow a single learning step on one example: the guess, the error, then the way back through every brick.
Each brick shows how its output should change, the wires glow as thick as the blame flowing back through them, and the panel says what
that kind of brick does with it (a ReLU passes nothing back where it was zero). Then every weight moves a little, and the same example
runs again.

![One learning step on the digit model: the way back has reached a ReLU, the wires below it glow with blame, and the panel shows how its output should change](docs/images/one-step.jpg)

**Your own activation.** Type an activation as a formula in x, like `x * sigmoid(x)` or `max(x, a*x)`, where `a` and `b` are numbers
the model learns. Every activation shows its curve, this example's numbers on it, and its slope, which is what the push is multiplied by
on the way back. Here the model moved `a` from 0.1 to −0.23, turning a leaky ReLU into a V.

![A Custom activation brick with the formula max(x, a*x): its curve, now a V because the model learned a = −0.23, this example's numbers on it, and its slope](docs/images/custom-activation.jpg)

**Look inside a trained model.** Download one from Hugging Face and it opens as bricks with everything it learned. Here DeiT-tiny, a
transformer that cuts a photo into 196 squares, shows where it looks in a photo of a ship. Give it a fresh last brick for your own classes and only that
brick starts over: that's fine-tuning.

![DeiT-tiny opened as bricks, every one marked trained, with a heat map over a ship photo showing which squares its class token looks at](docs/images/trained-model.jpg)

**Language models too.** A tiny GPT learning to write stories: each Transformer Block shows who looks at whom. With Causal on,
the triangle shows that no character ever looks ahead.

![Attention map of a tiny GPT: a lower triangle, each character looking only at earlier ones](docs/images/attention.jpg)

**Train for real.** Live loss and accuracy, a confusion matrix, and for other tasks the decision boundary, sample predictions or
the text it writes after each epoch.

![The Train tab after three epochs on MNIST: 99% validation accuracy, loss and accuracy curves, confusion matrix](docs/images/train.jpg)

**Deploy.** One click gives a REST endpoint and a playground: draw a digit and it reads it. Or download it as PyTorch, ONNX,
TorchScript or a Docker bundle.

![The Deploy tab: a hand-drawn 7 recognized with 98% confidence, plus the API endpoint and export options](docs/images/deploy.jpg)

## What's in the box

| Step | What you get |
|---|---|
| **Build** | Drag-and-drop canvas with 33 layer bricks (Linear, Conv, Pooling, BatchNorm, Dropout, LSTM/GRU, Self-Attention, Transformer with a causal/GPT switch, Add/Concat for skip connections…), plus a **Custom activation**: your own formula in x, with numbers it learns, read by a small parser of its own (nothing you type ever runs as Python code). Live shape inference, inline errors with fixes, undo/redo, "View as PyTorch". Templates include a Digit transformer and a Tiny GPT. |
| **Understand** | *Data flow*: one real example (a digit, a table row, a piece of text you can type) runs through the model as you edit it, and each brick shows its output: feature maps, sequences, numbers, attention maps (with Causal on you can see that no position looks ahead), and the final guess against chance. Weights are random until you train, but stable per brick, so a change you make shows only its own effect. Click a brick for a plain-English card: what it does, why you'd use it, what it does to your data, the data going in and coming out, and what to look for. Activations show their curve, with this example's numbers on it and the slope. |
| **Watch it learn** | Press play on the Build tab and the model trains right there, a few steps at a time, while every brick's picture updates: feature maps sharpen, attention finds its pattern, the guess gets right. A curve shows how often it's right on examples it never trains on. For 2-D data (Spirals, Moons, Circles) every brick is drawn over the whole plane: watch the first Linear draw straight lines, ReLU fold them, the next layers bend them into curves, and the Output paint the answer around the data. Edit a brick and it starts learning again. |
| **Look inside** | *What it learned*: first-layer conv filters and per-pixel weights as little pictures, and a map of the embedding table where similar characters drift together. *Why this guess?*: the pixels, characters, fields or time steps that pushed the model toward its answer (integrated gradients). *Where it's wrong*: the held-out examples it still gets wrong, most confident first; click one to follow it through the bricks. |
| **One step, slowly** | Follow one learning step on the example you're looking at: the forward pass, the error at the Output (the right answer minus what it said), the way back brick by brick (each brick's push, the blame reaching it in plain words, wires glowing with it), the change to every weight, and the same example one step later, plus what the step did to examples it never trains on. Pick a small, medium or big step to see why learning takes small ones. |
| **Race two versions** | Pin your model as A, change something (remove a ReLU, shrink a layer), and both learn side by side from the same starting weights on the same batches, with two curves, a plain-words list of what differs, and (for 2-D data) both guess maps. "Go back to A" restores A with what it learned. |
| **Trained models** | Open models from Hugging Face as bricks with everything they learned. Small ones first: ResNet-18 trained on CIFAR-10 (about 95% right on Brick's own photos, no training needed), MobileNetV2, DeiT-tiny, TinyStories-8M and 1M, and a tiny BERT for sentiment. Bigger ones too: ResNet-18, GPT-2 small and DistilBERT. Or paste the name of any ResNet, MobileNetV2, ViT/DeiT, GPT-2/GPT-Neo or BERT/DistilBERT model up to 1.2 GB. Only `.safetensors` weights are downloaded (numbers, never code). Each brick keeps its learned numbers while its size fits, so resizing the last one fine-tunes the model. Checked against the original models: the same answers. |
| **Train** | Built-in datasets (Spirals, Moons, Circles, Sine forecasting, MNIST, Fashion-MNIST, CIFAR-10, Tiny Stories, Python Code, Short reviews), or upload your own CSV (any column → classification/regression), a `.txt` file (teach a language model to write like it) or a zip of image folders. A downloaded model gets the data the way it expects it: photos resized and colored like its own training photos, text split into its own word pieces. Adam/AdamW/SGD, LR schedules, augmentation, and Apple GPU (MPS), CUDA or CPU. Live loss/accuracy charts, decision boundary, confusion matrix, sample predictions, and for language models perplexity plus the text it writes after each epoch. |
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
  brick/backprop.py    one step, slowly: the backward pass on one example, brick by brick
  brick/hub.py         models from Hugging Face: download, turn into bricks, keep what they learned
  brick/formula.py     custom activations: a safe formula parser, and the formula as torch code
  brick/codegen.py     graph → readable standalone PyTorch code (same parameter names as the trained weights)
  brick/datasets.py    built-in + uploaded datasets, preprocessing specs
  brick/text.py        text corpora for language models (character-level, works offline) and the Short reviews sentences
  brick/trainer.py     background training runs with live metrics
  brick/preprocess.py  input preprocessing and text generation, shared by training, the API and exported bundles
  brick/deploy.py      prediction endpoints and exports
data/      your projects, runs, trained models and uploads (created on first run; override with BRICK_DATA)
```

A model is plain JSON (`{nodes, edges}`), so projects are easy to version, diff and share.

## License

[MIT](LICENSE)
