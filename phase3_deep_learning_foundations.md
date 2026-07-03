# Phase 3 — Deep Learning Foundations

> **Scope:** the mechanics of neural networks from first principles — a net built and back-propagated by hand in NumPy, then the concepts that make training work (activations, losses, optimizers, initialization, normalization, regularization), then PyTorch as the tool, and finally CNNs and RNNs — ending on *why RNNs were replaced by attention*, which hands you straight into your Phase 4 transformer strengths.
>
> **Why the from-scratch part is non-negotiable:** Anyone can call `model.fit()`. In interviews and in debugging, the people who stand out can say *what the gradient of this loss w.r.t. this weight actually is* and *why the loss isn't going down*. Deriving backprop once, by hand, converts PyTorch from magic into bookkeeping. That's the whole point of this phase — earn the mechanistic understanding before leaning on the framework.
>
> **Prereqs:** Phase 1 NumPy (broadcasting, axis semantics, numerically stable softmax — you'll use all of it) and Phase 2's bias–variance/regularization intuition (deep nets are just very high-variance function approximators).
>
> **How to use:** read → do the section's drills → answer its Q&A aloud → move on. The from-scratch net in §6 should be typed out from memory at least once.

---

## Table of Contents
1. [From neuron to network](#1-from-neuron-to-network)
2. [Activation functions](#2-activation-functions)
3. [Loss functions](#3-loss-functions)
4. [Gradient descent & optimizers](#4-gradient-descent--optimizers)
5. [Backpropagation — the deep dive](#5-backpropagation--the-deep-dive)
6. [A neural net from scratch in NumPy](#6-a-neural-net-from-scratch-in-numpy)
7. [Initialization & normalization](#7-initialization--normalization)
8. [Regularization in deep learning](#8-regularization-in-deep-learning)
9. [PyTorch mechanics](#9-pytorch-mechanics)
10. [CNNs](#10-cnns)
11. [RNNs — and why they were replaced](#11-rnns--and-why-they-were-replaced)
12. [The Phase 3 project (image classifier)](#12-the-phase-3-project-image-classifier)
13. [Consolidated interview Q&A](#13-consolidated-interview-qa)
14. [Drills](#14-drills)
15. [One-page cheatsheet](#15-one-page-cheatsheet)

---

## 1. From neuron to network

### 1.1 The neuron
A single artificial neuron is exactly the linear model from Phase 2 plus a nonlinearity: it computes a weighted sum of inputs, adds a bias, and passes the result through an **activation function**:

`output = activation(w · x + b)`

Stack neurons into a **layer** (each neuron sees the same inputs, has its own weights), stack layers into a **network**. In matrix form, one layer is `A = activation(X W + b)` where `X` is `(batch, d_in)`, `W` is `(d_in, d_out)`, `b` is `(d_out,)`, output `(batch, d_out)`. The whole network is just repeated matmul → activation.

### 1.2 Why nonlinearity is the whole game
Compose two linear layers and you get `(XW₁)W₂ = X(W₁W₂)` — still linear. **Without nonlinear activations, a 100-layer net collapses to a single linear model.** The activation between layers is what lets the network represent curves, interactions, and hierarchical features. The **universal approximation theorem** says a net with one hidden layer and enough units can approximate any continuous function — but "enough units" can be astronomically many, which is *why depth matters*: deep nets represent complex functions far more parameter-efficiently than shallow-but-wide ones.

---

## 2. Activation functions

| Activation | Formula | Range | Gradient behavior | Use |
|---|---|---|---|---|
| **Sigmoid** | `1/(1+e^-x)` | (0,1) | saturates → **vanishing gradient**; not zero-centered | output layer for binary prob; avoid in hidden layers |
| **Tanh** | `(e^x−e^-x)/(e^x+e^-x)` | (−1,1) | zero-centered but still saturates | old RNNs; better than sigmoid but still vanishes |
| **ReLU** | `max(0, x)` | [0,∞) | no positive saturation, cheap; **dying ReLU** (stuck at 0) | default hidden-layer choice |
| **Leaky ReLU** | `x if x>0 else αx` | (−∞,∞) | small negative slope fixes dying units | when ReLU units die |
| **GELU** | `x·Φ(x)` (smooth) | ≈(−0.17,∞) | smooth, works well in transformers | transformers/modern nets (you know this from Phase 4 work) |

**The two failure modes to name in interviews:**
- **Vanishing gradient** — sigmoid/tanh derivatives are ≤0.25/≤1 and near-zero when saturated; multiplied across many layers, the gradient shrinks toward zero and early layers stop learning. ReLU largely fixes this on the positive side (derivative = 1).
- **Dying ReLU** — a unit whose input is always negative outputs 0 with 0 gradient forever. Leaky ReLU / careful init / lower learning rate mitigate it.

Default: **ReLU** in hidden layers (or GELU for transformer-style nets); **sigmoid** for a single binary output, **softmax** for multi-class outputs.

---

## 3. Loss functions

The loss defines *what "wrong" means*, and its gradient drives learning.

- **Regression → MSE** (`mean((ŷ−y)²)`): smooth, penalizes big errors quadratically (Phase 2 RMSE intuition). MAE (L1) is more outlier-robust but non-smooth at 0.
- **Binary classification → binary cross-entropy** (log-loss): `−[y·log(p) + (1−y)·log(1−p)]`, with a sigmoid output.
- **Multi-class → categorical cross-entropy** with a **softmax** output: `−Σ yᵢ log(pᵢ)`.

**Why softmax + cross-entropy are paired:** softmax turns logits into a probability distribution; cross-entropy measures the distance between that distribution and the true labels. Their combination has a beautifully clean gradient (see §5.4) — the gradient of the loss w.r.t. the pre-softmax logits is simply `(predicted − true)`. This is the same log-loss you met in Phase 2, now as a differentiable training objective. (Numerically, frameworks fuse them — PyTorch's `CrossEntropyLoss` takes raw logits and applies log-softmax internally for stability; **don't** softmax before it.)

---

## 4. Gradient descent & optimizers

### 4.1 The core loop
Learning = minimize the loss by moving weights **downhill** along the gradient:

`w ← w − η · ∂L/∂w`   (η = learning rate)

- **Batch GD** — gradient over the *whole* dataset per step: stable but slow/memory-heavy.
- **SGD** — gradient over *one* sample: noisy, fast, the noise can help escape shallow minima.
- **Mini-batch GD** — gradient over a small batch (32–512): the practical default; balances stability, speed, and GPU utilization.

### 4.2 Learning rate — the single most important hyperparameter
Too high → divergence/oscillation; too low → crawling, stuck in bad regions. Diagnose from the loss curve: exploding/NaN → lower it; flat-and-slow → raise it. Use **LR schedules** (step decay, cosine annealing) and, for transformers/large models, **warmup** (ramp up from ~0 over the first steps to avoid early instability — you've seen this in the transformer world).

### 4.3 The optimizer family
- **Momentum** — accumulate a velocity (EMA of past gradients) → smooths updates, accelerates through ravines, dampens oscillation.
- **RMSProp** — divide the step by a running average of squared gradients → per-parameter adaptive learning rates.
- **Adam** — **momentum + RMSProp + bias correction**. The robust default; converges fast with little tuning.
- **AdamW** — Adam with **decoupled weight decay** (regularization applied directly to weights, not folded into the gradient). The correct default for modern nets and transformers; plain Adam's L2 interacts badly with the adaptive scaling.

Interview one-liner: *"I default to AdamW with a warmup + cosine schedule; SGD+momentum still edges it out on some vision tasks with heavy tuning."*

---

## 5. Backpropagation — the deep dive

> This is the heart of Phase 3. Backprop is just the **chain rule applied over a computational graph**, reusing intermediate results so it costs about the same as one forward pass.

### 5.1 The computational graph
A network is a graph of operations. The **forward pass** computes outputs and *caches* the intermediate values. The **backward pass** walks the graph in reverse, multiplying local derivatives (chain rule) to get `∂L/∂(each parameter)`. Caching forward activations is what makes it efficient — you reuse them instead of recomputing.

### 5.2 Chain rule, concretely
For a composition `L = f(g(h(w)))`, `∂L/∂w = ∂L/∂f · ∂f/∂g · ∂g/∂h · ∂h/∂w`. Backprop computes these right-to-left, carrying an "upstream gradient" into each node, where each node multiplies by its **local** derivative and passes the result to its inputs.

### 5.3 Worked backward pass for a 2-layer net
Forward (batch `X`, one-hot labels `Y`, `N` = batch size):
```
z1 = X·W1 + b1
a1 = ReLU(z1)
z2 = a1·W2 + b2
P  = softmax(z2)          # predictions
L  = −(1/N)·Σ Y·log(P)    # cross-entropy
```
Backward (the gradients, in order):
```
dz2 = (P − Y) / N              # ← the clean softmax+CE result (§5.4)
dW2 = a1ᵀ · dz2
db2 = sum(dz2, axis=0)
da1 = dz2 · W2ᵀ
dz1 = da1 * ReLU'(z1)          # elementwise; ReLU'(z)=1 if z>0 else 0
dW1 = Xᵀ · dz1
db1 = sum(dz1, axis=0)
```
Notice the pattern: for a linear layer `out = in·W + b`, the gradients are `dW = inᵀ·d_out`, `db = sum(d_out)`, `d_in = d_out·Wᵀ`. Memorize that triple — every dense layer's backward pass is those three lines.

### 5.4 The softmax + cross-entropy gradient (derive this once)
For softmax output `P` and one-hot target `Y`, the gradient of the cross-entropy loss w.r.t. the **logits** `z2` is exactly:

`∂L/∂z2 = P − Y`

The cross terms from the softmax Jacobian and the log in cross-entropy cancel perfectly, leaving "prediction minus truth." This is *why* frameworks fuse softmax into the loss, and it's a favorite whiteboard question — be ready to state the result and sketch why it's so clean.

### 5.5 Vanishing / exploding gradients (the depth problem)
Because backprop multiplies many local derivatives, in a deep net those products can shrink toward zero (**vanishing** — early layers barely learn) or blow up (**exploding** — unstable/NaN loss). Mitigations you should be able to list: ReLU-family activations, good initialization (§7), normalization layers (§7), residual/skip connections (§10), and **gradient clipping** for exploding gradients (especially in RNNs).

---

## 6. A neural net from scratch in NumPy

Type this out from memory at least once — it's the deliverable-before-the-deliverable. Everything above, made concrete:

```python
import numpy as np

def relu(z):        return np.maximum(0, z)
def relu_grad(z):   return (z > 0).astype(z.dtype)

def softmax(z):                       # numerically stable (Phase 1 §1.6)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

class TwoLayerNet:
    def __init__(self, d_in, d_hidden, d_out):
        # He initialization for ReLU (§7)
        self.W1 = np.random.randn(d_in, d_hidden) * np.sqrt(2.0 / d_in)
        self.b1 = np.zeros(d_hidden)
        self.W2 = np.random.randn(d_hidden, d_out) * np.sqrt(2.0 / d_hidden)
        self.b2 = np.zeros(d_out)

    def forward(self, X):
        self.X  = X
        self.z1 = X @ self.W1 + self.b1
        self.a1 = relu(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.P  = softmax(self.z2)
        return self.P

    def loss(self, P, Y):                       # Y one-hot
        N = Y.shape[0]
        return -np.sum(Y * np.log(P + 1e-9)) / N

    def backward(self, Y):
        N   = Y.shape[0]
        dz2 = (self.P - Y) / N                   # softmax+CE gradient
        dW2 = self.a1.T @ dz2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * relu_grad(self.z1)
        dW1 = self.X.T @ dz1
        db1 = dz1.sum(axis=0)
        return dW1, db1, dW2, db2

    def step(self, grads, lr):
        dW1, db1, dW2, db2 = grads
        self.W1 -= lr * dW1;  self.b1 -= lr * db1
        self.W2 -= lr * dW2;  self.b2 -= lr * db2

# training loop
net = TwoLayerNet(d_in=784, d_hidden=128, d_out=10)
for epoch in range(epochs):
    for Xb, Yb in batches(X_train, Y_train, batch_size=64):
        P = net.forward(Xb)
        L = net.loss(P, Yb)
        grads = net.backward(Yb)
        net.step(grads, lr=0.1)
```
If you can write this cold and explain each line's shape and gradient, you understand PyTorch's internals. **Sanity check:** run **gradient checking** — compare your analytic gradients against numerical ones `(L(w+ε) − L(w−ε)) / 2ε`; they should match to ~1e-6. This is the classic way to prove your backward pass is correct.

---

## 7. Initialization & normalization

### 7.1 Why initialization matters
- **All-zeros** → every neuron in a layer computes the same thing and gets the same gradient → they never differentiate (**symmetry** never breaks). Never initialize weights to zero (biases-to-zero is fine).
- **Too large / too small** → activations and gradients explode or vanish through depth.
- **Xavier/Glorot** (variance ∝ `1/n_in` or `2/(n_in+n_out)`) → keeps activation variance stable for **tanh/sigmoid**.
- **He/Kaiming** (variance ∝ `2/n_in`) → the right choice for **ReLU** (accounts for ReLU zeroing half the activations). Used in the from-scratch net above.

### 7.2 Normalization layers
- **BatchNorm** — normalizes each feature across the **batch** dimension (per-channel mean/var over the batch), then learns a scale+shift. Speeds up and stabilizes training, acts as mild regularization. **Weaknesses:** batch-size dependent, awkward for tiny batches and for sequence models, and behaves differently in train vs eval (uses running stats at eval — a common bug source).
- **LayerNorm** — normalizes across the **feature** dimension per **sample** (independent of batch size). This batch-independence is exactly why **transformers use LayerNorm** — variable sequence lengths and small effective batches make BatchNorm impractical. You already rely on this in your attention work; here's the *why*.

Mnemonic: **BatchNorm normalizes down the batch (per feature); LayerNorm normalizes across features (per example).**

---

## 8. Regularization in deep learning

Deep nets are extremely high-capacity → high variance → they will overfit given the chance. The levers (a Phase 2 callback, now DL-specific):

- **Dropout** — randomly zero a fraction `p` of activations during training → prevents co-adaptation, approximates an ensemble. **Off at eval time** (that's what `model.eval()` handles — forgetting it is a classic bug).
- **Weight decay (L2)** — penalize large weights (via AdamW's decoupled decay). The DL name for Ridge.
- **Early stopping** — halt when validation loss stops improving; save the best checkpoint.
- **Data augmentation** — synthetically expand the dataset (flips, crops, rotations, color jitter for images; you'll use this in the project). Often the single biggest regularizer in vision.
- **Batch/Layer norm** — provide a mild regularizing effect as a side benefit.

Diagnosis is identical to Phase 2: train loss ≪ val loss → overfitting → add regularization/data/augmentation; both high → underfitting → bigger model / train longer / higher LR.

---

## 9. PyTorch mechanics

### 9.1 Tensors & autograd
A `torch.Tensor` is NumPy-like with two superpowers: it lives on a **device** (CPU/GPU) and it **records operations** for automatic differentiation. Set `requires_grad=True` (parameters do this automatically) and PyTorch builds the computational graph on the fly; `loss.backward()` runs backprop and fills each parameter's `.grad`.

### 9.2 The canonical training loop (annotated — know it cold)
```python
model = MyNet().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()          # expects RAW logits (applies log-softmax internally)

for epoch in range(num_epochs):
    model.train()                          # dropout ON, batchnorm uses batch stats
    for X, y in train_loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()              # (1) clear old grads — they ACCUMULATE otherwise
        logits = model(X)                  # (2) forward
        loss = criterion(logits, y)        # (3) compute loss
        loss.backward()                    # (4) backprop -> fills .grad
        optimizer.step()                   # (5) update weights

    model.eval()                           # dropout OFF, batchnorm uses running stats
    with torch.no_grad():                  # no graph/grad tracking -> faster, less memory
        # ... validation loop ...
```
**The five gotchas that cause 90% of PyTorch bugs:**
1. Forgetting `optimizer.zero_grad()` → gradients accumulate across batches.
2. Forgetting `model.train()` / `model.eval()` → dropout & batchnorm behave wrong at eval.
3. Forgetting `torch.no_grad()` in eval/inference → wasted memory, potential OOM.
4. Applying softmax before `CrossEntropyLoss` → double softmax, broken training.
5. Mismatched devices (tensor on CPU, model on GPU) → runtime error.

### 9.3 Dataset & DataLoader
Subclass `Dataset` (implement `__len__` and `__getitem__`) to define how one example is loaded/transformed; wrap in a `DataLoader` for batching, shuffling, and parallel loading (`num_workers`). This cleanly separates data plumbing from the model.

### 9.4 GPU & mixed precision (AMP)
Move model + data with `.to('cuda')`. **Mixed precision** runs most ops in float16/bfloat16 (faster, ~half the memory) while keeping a float32 master copy and using **loss scaling** to avoid gradient underflow — via `torch.cuda.amp.autocast()` + `GradScaler`. Standard for training anything sizeable; you've touched the inference side of low precision in your quantization work — this is the training-time analogue.

---

## 10. CNNs

### 10.1 The core idea
Dense layers treat an image as a flat vector — throwing away spatial structure and needing a weight per pixel per neuron (millions of parameters). Convolutions fix this with three ideas:
- **Local receptive fields** — each neuron looks at a small patch, matching how visual features are local.
- **Weight sharing** — the same small filter slides across the whole image → drastically fewer parameters and the ability to detect a feature *anywhere*.
- **Translation equivariance** — because the filter is shared, a feature shifted in the input shifts in the output. (**Pooling** then adds a degree of translation *invariance*.)

### 10.2 The mechanics
A **filter/kernel** (e.g. 3×3) slides over the input computing dot products → a **feature map**. Key knobs:
- **Stride** — step size of the slide (larger stride → smaller output, downsampling).
- **Padding** — add border pixels to control output size ("same" padding preserves spatial dims).
- **Channels** — filters span all input channels; each layer has many filters → many output channels.
- Output spatial size = `⌊(W − K + 2P)/S⌋ + 1`. Parameters per conv layer = `(K·K·C_in + 1)·C_out` — far fewer than a dense equivalent.

**Pooling** (max/average) downsamples feature maps → shrinks spatial size, adds translation invariance, widens the effective receptive field.

### 10.3 Feature hierarchy & architectures
Stacked conv layers learn a **hierarchy**: early layers detect edges/textures, middle layers detect parts, deep layers detect objects. Architectures worth knowing by name: **LeNet** (the origin), **AlexNet** (kicked off the DL era), **VGG** (deep, uniform 3×3 stacks), and **ResNet** — whose **skip/residual connections** (`out = F(x) + x`) let gradients flow through identity shortcuts, solving the degradation/vanishing problem that blocked very deep nets. Residual connections are the same trick transformers use — another Phase 4 bridge.

---

## 11. RNNs — and why they were replaced

### 11.1 What RNNs do
RNNs process sequences one step at a time, carrying a **hidden state** that summarizes everything seen so far: `hₜ = activation(W·xₜ + U·hₜ₋₁ + b)`. Unroll across time and it's a very deep net that **shares weights across time steps**. Trained by **backpropagation through time (BPTT)** — backprop over the unrolled graph.

### 11.2 The core weakness
Because BPTT multiplies gradients across every time step, they **vanish or explode** over long sequences → RNNs struggle to learn **long-range dependencies** (the start of a paragraph influencing the end). Gradient clipping handles explosion; vanishing needed a structural fix.

### 11.3 LSTM & GRU
- **LSTM** adds a **cell state** with **gates** (forget / input / output) that control what information is kept, added, and exposed. The additive cell-state path gives a more constant error flow → learns longer dependencies than a vanilla RNN.
- **GRU** — a simpler two-gate (reset/update) variant, fewer parameters, often comparable performance.

### 11.4 Why transformers replaced them (the bridge to Phase 4)
Even with gates, RNNs have two fatal limits:
1. **Inherently sequential** — step *t* needs step *t−1*, so training **can't parallelize across the sequence**. On modern hardware this is crippling.
2. **Long-range dependencies remain hard** — information still has to pass through many sequential steps.

**Attention** solves both: it lets every position attend **directly** to every other position (constant path length for long-range dependencies) and the whole sequence is processed **in parallel**. That's precisely why the field moved to transformers — and it's exactly the terrain you already know deeply (QKV, MHA/MQA/GQA, KV cache, FlashAttention). Phase 3 ends where your existing strength begins: you now have the mechanistic foundation (backprop, LayerNorm, residuals, softmax gradients) that transformers are built from.

---

## 12. The Phase 3 project (image classifier)

**Goal (from your roadmap):** an image classifier trained and evaluated *properly* — train/val/test discipline, augmentation, and an explicit overfitting diagnosis. The rigor is the deliverable, not the accuracy.

### 12.1 Workflow
1. **Data & splits** — pick a real dataset (CIFAR-10, or a Kaggle image set). Proper train/val/test; the same discipline as Phase 1 (no test peeking).
2. **`Dataset` + `DataLoader`** — with **augmentation on the training set only** (random crop/flip/color jitter); val/test get deterministic preprocessing (a subtle leakage point — never augment or fit normalization stats using val/test).
3. **Model** — a small CNN from scratch first (conv → ReLU → pool blocks → dense head), then optionally **transfer learning** (a pretrained ResNet, fine-tuned) to see the gap.
4. **Train loop** — the §9.2 canonical loop with AdamW, an LR schedule, and mixed precision if on GPU.
5. **Diagnose overfitting** — plot train vs val loss/accuracy curves; if they diverge, add augmentation/dropout/weight decay (Phase 2 + §8 logic). *This diagnosis is the point of the project.*
6. **Evaluate once** on test — accuracy, per-class confusion matrix, and a look at misclassified examples.

### 12.2 What "done well" looks like
Correct split hygiene (augmentation train-only), a documented overfitting diagnosis with the curves, a baseline (from-scratch CNN) vs transfer-learning comparison, and a short write-up of what regularization helped and why. Same as prior phases: this becomes a Phase 9 STAR story ("diagnosed overfitting via learning curves, cut the train–val gap with augmentation + dropout, improved test accuracy by X").

---

## 13. Consolidated interview Q&A

**Q1. Why do neural nets need nonlinear activations?**
Composing linear layers yields another linear function, so without nonlinearity a deep net collapses to a single linear model. Activations let the network represent nonlinear functions, interactions, and hierarchical features.

**Q2. Walk me through backpropagation.**
It's the chain rule over the computational graph. The forward pass caches intermediate activations; the backward pass propagates the loss gradient in reverse, each node multiplying the upstream gradient by its local derivative to produce gradients for its inputs and parameters. Cost ≈ one forward pass because intermediates are reused.

**Q3. What's the gradient of softmax + cross-entropy w.r.t. the logits?**
Exactly `predicted − true` (P − Y). The softmax Jacobian and the log cancel cleanly, which is why frameworks fuse the two and take raw logits.

**Q4. What causes vanishing gradients and how do you fix them?**
Backprop multiplies many local derivatives; with saturating activations (sigmoid/tanh) these products shrink toward zero, so early layers stop learning. Fixes: ReLU-family activations, good init (He/Xavier), normalization layers, residual connections. Exploding gradients → gradient clipping.

**Q5. ReLU vs sigmoid for hidden layers?**
ReLU: no positive-side saturation (derivative 1), cheap, mitigates vanishing gradients — the default. Sigmoid saturates and isn't zero-centered, causing vanishing gradients; reserve it for a binary output. ReLU's risk is "dying" units, addressed by Leaky ReLU.

**Q6. Adam vs SGD, and what is AdamW?**
Adam combines momentum (first moment) and RMSProp (adaptive per-parameter LR via second moment) with bias correction — fast, low-tuning default. AdamW decouples weight decay from the gradient update, which is the correct regularization for adaptive optimizers and the modern default.

**Q7. Why initialize weights carefully? Why not zeros?**
Zeros make all neurons in a layer identical with identical gradients — symmetry never breaks, so they never differentiate. Scaled init (Xavier for tanh/sigmoid, He for ReLU) keeps activation/gradient variance stable through depth, preventing vanishing/exploding signals.

**Q8. BatchNorm vs LayerNorm — and why do transformers use LayerNorm?**
BatchNorm normalizes each feature across the batch (batch-size dependent, train/eval differ). LayerNorm normalizes across features per example, independent of batch size — which suits variable-length sequences and small effective batches, so transformers use it.

**Q9. What does dropout do, and what happens at eval time?**
During training it randomly zeros a fraction of activations to prevent co-adaptation (an implicit ensemble). At eval it's turned off (activations scaled appropriately) — handled by `model.eval()`. Forgetting to switch modes is a classic bug.

**Q10. The five things that break a PyTorch training loop?**
Missing `zero_grad()` (grads accumulate); missing `train()/eval()` (dropout/BN misbehave); missing `no_grad()` in eval (memory blowup); softmaxing before `CrossEntropyLoss` (double softmax); device mismatch (CPU vs GPU tensors).

**Q11. Why are CNNs better than dense nets for images?**
Local receptive fields + weight sharing exploit spatial structure with far fewer parameters, and the shared filters give translation equivariance (pooling adds invariance). Stacked convs learn a feature hierarchy from edges to objects.

**Q12. What do residual/skip connections solve?**
They let gradients flow through identity shortcuts (`out = F(x)+x`), addressing the vanishing-gradient/degradation problem that prevented very deep networks from training — enabling ResNet-depth models. Transformers use the same trick.

**Q13. Why were RNNs replaced by transformers?**
RNNs are inherently sequential (no parallelism across time) and still struggle with long-range dependencies even with LSTM/GRU gates. Attention connects any two positions directly (constant path length) and processes the whole sequence in parallel — better long-range modeling and vastly better hardware utilization.

**Q14. What is mixed-precision training?**
Running most ops in float16/bfloat16 for speed and memory savings while keeping a float32 master weight copy and applying loss scaling to prevent gradient underflow. Standard for large-model training on GPUs.

**Q15. How do you diagnose and fix overfitting in a deep net?**
Compare train vs validation loss/accuracy; a widening gap = overfitting. Fixes: more data / augmentation, dropout, weight decay, early stopping, or a smaller model. Both losses high = underfitting → bigger model, train longer, higher LR.

---

## 14. Drills

**From scratch (the core)**
1. Implement the 2-layer NumPy net from §6 from memory; train it on a small dataset (e.g. MNIST subset) to a reasonable accuracy.
2. Add **gradient checking**: verify your analytic gradients against numerical `(L(w+ε)−L(w−ε))/2ε` to ~1e-6.
3. Derive on paper the gradient of softmax + cross-entropy and show it equals `P − Y`.
4. Extend the net to 3 layers; confirm the linear-layer gradient triple (`dW = inᵀd_out`, `db = Σd_out`, `d_in = d_outWᵀ`) generalizes.

**Optimization & training**
5. Train the same net with SGD, SGD+momentum, and Adam; plot loss curves and compare convergence.
6. Sweep learning rate across orders of magnitude; produce the classic "too low / just right / diverging" loss-curve trio.
7. Swap He init for zero init and for large-variance init; observe symmetry failure and instability.

**PyTorch**
8. Re-implement the from-scratch net in PyTorch (`nn.Module` + the canonical loop); confirm matching results.
9. Deliberately trigger each of the five PyTorch bugs (skip `zero_grad`, skip `eval()`, double softmax, device mismatch, skip `no_grad`) and observe the symptom of each.
10. Build a `Dataset`/`DataLoader` with train-only augmentation; verify val/test aren't augmented.

**CNN / RNN**
11. Train a small CNN on CIFAR-10; plot train/val curves and reduce the gap with augmentation + dropout.
12. Compute conv output sizes and parameter counts by hand for a few (kernel, stride, padding) configs; verify against PyTorch.
13. Train a vanilla RNN on a long-sequence task, watch it fail on long-range dependencies, then swap in an LSTM and compare.

---

## 15. One-page cheatsheet

**Fundamentals**
- Neuron = `activation(w·x + b)`; without nonlinearity a deep net collapses to linear. Depth = parameter-efficient expressiveness.
- Activations: **ReLU** default (dying-unit risk → Leaky), sigmoid/tanh saturate (vanishing gradients), GELU for transformers.
- Losses: MSE (regression), cross-entropy + softmax (multi-class), BCE + sigmoid (binary). Feed **raw logits** to PyTorch `CrossEntropyLoss`.

**Backprop**
- Chain rule over a cached computational graph; ≈1 forward-pass cost.
- Linear-layer gradients: `dW = inᵀ·d_out`, `db = Σ d_out`, `d_in = d_out·Wᵀ`.
- softmax+CE gradient w.r.t. logits = **P − Y**.
- Vanishing/exploding from multiplied derivatives → ReLU, good init, norm layers, residuals, gradient clipping.

**Optimization**
- Mini-batch GD default. LR is the top hyperparameter (schedules + warmup).
- **AdamW** default (momentum + RMSProp + decoupled decay); SGD+momentum for some vision.

**Init & norm**
- Never zero-init weights (symmetry). He for ReLU, Xavier for tanh/sigmoid.
- **BatchNorm** = across batch per feature (batch-dependent, train/eval differ). **LayerNorm** = across features per example (batch-independent → transformers).

**Regularization**
- Dropout (off at eval), weight decay (L2), early stopping, **augmentation** (biggest in vision).
- Train ≪ val loss → overfit → regularize/augment; both high → underfit → bigger/longer/higher LR.

**PyTorch loop (5 gotchas)**
- `zero_grad` → `forward` → `loss` → `backward` → `step`. `train()`/`eval()`; `no_grad()` in eval; don't softmax before `CrossEntropyLoss`; keep tensors + model on the same device. Mixed precision = autocast + GradScaler.

**CNN**
- Local receptive fields + weight sharing + translation equivariance; pooling → invariance. Output = `⌊(W−K+2P)/S⌋+1`; params = `(K·K·C_in+1)·C_out`. Hierarchy: edges → parts → objects. ResNet skip = `F(x)+x`.

**RNN → transformer**
- Hidden state + BPTT; vanishing gradients over time → LSTM/GRU gates. Replaced because RNNs are sequential (no parallelism) and long-range-weak; attention = direct all-to-all connections + full parallelism.

---

*End of Phase 3 — the mechanistic foundation is now in place. Phase 4 (Transformers & NLP) is marked fast-track for you, so I'll pitch it as gap-filling + interview articulation over your existing attention/KV-cache/FlashAttention depth: tokenization (BPE/SentencePiece), positional encodings, the pretraining → fine-tuning → instruction-tuning → RLHF/DPO distinctions, and the LoRA/QLoRA fine-tuning project — formalized for clean interview answers rather than taught from zero.*
