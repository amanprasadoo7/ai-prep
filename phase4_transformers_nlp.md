# Phase 4 — Transformers & NLP

> **Scope:** the transformer stack end to end — tokenization, embeddings, positional encoding, attention, the block architecture — plus the training-regime taxonomy (pretraining → SFT → instruction-tuning → RLHF/DPO) and parameter-efficient fine-tuning (LoRA/QLoRA), landing on the LoRA fine-tuning project.
>
> **How this phase is weighted (per your roadmap — fast-track):** you already have deep, working knowledge of attention, QKV, MHA/MQA/GQA, KV cache, and FlashAttention. So those sections here are written as **interview-ready articulation** — the crisp, whiteboard-able version of what you know, not a from-zero teach. The teaching depth goes where the genuine gaps are: **tokenization, positional encoding, and the training-regime distinctions** your roadmap says to "know cold." If a section feels like revision, it's meant to — use it to sharpen phrasing.
>
> **Prereqs:** Phase 3 (LayerNorm, residuals, softmax gradient, backprop) — transformers are assembled from exactly those parts.
>
> **How to use:** for the fast-track sections, practice *saying* the answer in 3–4 sentences; for the gap sections, do the drills. Cheatsheet is for revision.

---

## Table of Contents
1. [Tokenization (gap — deep)](#1-tokenization)
2. [Embeddings](#2-embeddings)
3. [Positional encoding (gap — deep)](#3-positional-encoding)
4. [Attention — formalized for interviews](#4-attention--formalized-for-interviews)
5. [The transformer architecture](#5-the-transformer-architecture)
6. [The training-regime taxonomy (know cold)](#6-the-training-regime-taxonomy-know-cold)
7. [Parameter-efficient fine-tuning: LoRA & QLoRA](#7-parameter-efficient-fine-tuning-lora--qlora)
8. [Scaling laws & emergent behavior](#8-scaling-laws--emergent-behavior)
9. [Evaluating LLMs](#9-evaluating-llms)
10. [The Phase 4 project (LoRA/QLoRA fine-tune)](#10-the-phase-4-project-loraqlora-fine-tune)
11. [Consolidated interview Q&A](#11-consolidated-interview-qa)
12. [Drills](#12-drills)
13. [One-page cheatsheet](#13-one-page-cheatsheet)

---

## 1. Tokenization

> A real gap area worth going deep — tokenization quietly explains a surprising number of LLM behaviors and interview trick questions.

### 1.1 Why it exists
Models operate on integers, not text. Tokenization maps a string to a sequence of integer **token IDs** (and back). The granularity choice is a trade-off:
- **Character-level** — tiny vocab, no unknown tokens, but very long sequences and the model must learn spelling/word structure from scratch.
- **Word-level** — short sequences, but a massive vocab, out-of-vocabulary (OOV) failures, and no sharing between "run/running/runs".
- **Subword-level** (the winner) — common words stay whole, rare words split into meaningful pieces. Balances vocab size and sequence length, and eliminates OOV.

### 1.2 Byte-Pair Encoding (BPE) — the core algorithm
Learn a vocabulary by greedily merging frequent adjacent pairs:
1. Start with a base vocab (characters, or **bytes**).
2. Count all adjacent symbol pairs in the corpus.
3. Merge the most frequent pair into a new token; record the merge rule.
4. Repeat until the target vocab size is reached.
Encoding a new string applies the learned merge rules in order. Rare words end up as several subwords; common words as one token.

### 1.3 The tokenizer family (know the distinctions)
| Tokenizer | Idea | Used by |
|---|---|---|
| **BPE** | greedy frequency merges | GPT-2 (byte-level), many |
| **Byte-level BPE** | BPE over raw bytes → any Unicode, no UNK ever | GPT-2/3/4 (`tiktoken`) |
| **WordPiece** | merges that maximize corpus likelihood (not raw frequency) | BERT |
| **Unigram LM** | start big, prune tokens to maximize likelihood; probabilistic segmentation | T5, many multilingual |
| **SentencePiece** | a *library* (BPE or Unigram) that treats text as a raw stream, encoding spaces as `▁` → language-agnostic, no pre-tokenization needed | Llama, T5, many |

### 1.4 Practical realities & interview hooks
- **Vocab size trade-off:** bigger vocab → shorter sequences (cheaper attention, faster) but a larger embedding/output matrix and rarer-token undertraining. Typical LLMs: 32k–128k+.
- **Special tokens:** `<bos>`, `<eos>`, `<pad>`, `<unk>`, plus chat-template tokens (`<|im_start|>` etc.). Getting these wrong silently breaks fine-tuning.
- **Why LLMs fumble spelling / character tasks** ("count the r's in strawberry", reversing strings): the model sees *tokens*, not characters — "strawberry" may be 2–3 tokens, so per-character reasoning is genuinely hard. Great interview explanation of a "dumb LLM" failure.
- **Cost & context are counted in tokens, not words** (~0.75 words/token in English, far worse for other languages and code) — directly drives API cost and context-window budgeting (Phase 5).
- **Whitespace/leading-space sensitivity:** " dog" and "dog" can be different tokens — a source of subtle prompt bugs.

---

## 2. Embeddings

### 2.1 Token embeddings
Each token ID indexes a row of a learned **embedding matrix** `(vocab_size × d_model)` — a lookup that turns discrete IDs into dense vectors the network can compute with. These are *learned* during training. Many models **tie** the input embedding and the output (unembedding/LM-head) weights to save parameters and improve consistency.

### 2.2 Static vs contextual
- **Static** (word2vec, GloVe) — one fixed vector per word regardless of context ("bank" is the same in "river bank" and "bank loan").
- **Contextual** (transformer hidden states) — the representation of a token depends on the whole sequence; "bank" gets different vectors in different sentences. This contextualization *is* what attention buys you.

### 2.3 Semantic geometry (bridge to Phase 5 RAG)
Embeddings place semantically similar items near each other; similarity is measured by **cosine similarity**. This is the exact foundation of retrieval in RAG — a query and relevant documents map to nearby vectors. Sentence/document embedding models (specialized for this) are a Phase 5 topic; here just anchor that "embeddings = meaning as geometry."

---

## 3. Positional encoding

> The other real gap. Self-attention is **permutation-invariant** — with no position signal, "dog bites man" and "man bites dog" look identical. Position must be injected.

### 3.1 The options, in historical order
- **Sinusoidal (original Transformer)** — fixed sine/cosine functions of position at different frequencies added to embeddings. No parameters, and in principle extrapolates to unseen lengths.
- **Learned absolute** (BERT, GPT-2) — a trainable position embedding per index. Simple, but **cannot extrapolate** beyond the trained max length.
- **Relative position** — encode the *distance* between tokens rather than absolute indices; better for generalization across lengths.
- **RoPE (Rotary Position Embedding)** — the modern default (Llama, Qwen, Mistral, etc.). **This is the one to know cold** (below).
- **ALiBi** — no positional embedding at all; instead adds a distance-proportional linear bias to attention scores, penalizing far-apart tokens. Extrapolates well.

### 3.2 RoPE — how it actually works (interview-ready)
RoPE **rotates** the query and key vectors by an angle proportional to their absolute position before the dot product. Because rotation is applied to both, the resulting `q·k` depends only on their **relative** offset `(m − n)`. So RoPE encodes relative position *through* absolute rotations — you get relative-position benefits with the efficiency of applying it once per token. It's applied to Q and K (not V), acts in each 2-D subspace of the head dimension, and generally extrapolates better than learned absolute encodings.

### 3.3 Context-length extension (topical)
Extending a model's context beyond its pretraining length usually means rescaling RoPE frequencies: **Position Interpolation** (squash positions into the trained range), **NTK-aware scaling**, and **YaRN** are the common methods. Good to name — long-context is a live interview topic, and it connects to the KV-cache memory cost you already know.

---

## 4. Attention — formalized for interviews

> You know these mechanisms. This section is the *tight verbal version* to deliver under time pressure.

### 4.1 Scaled dot-product attention
`Attention(Q,K,V) = softmax(QKᵀ / √d_k) · V`. Queries score against keys via dot product; softmax turns scores into weights; the output is the weighted sum of values. **Why divide by √d_k:** as head dimension grows, dot products grow in variance, pushing softmax into saturated regions with vanishing gradients; scaling keeps the logits well-conditioned. (One line, always asked.)

### 4.2 Self vs cross attention
Self-attention: Q, K, V all come from the same sequence (tokens attend to each other). Cross-attention: Q from one sequence, K/V from another (e.g. decoder attending to encoder outputs). Decoder-only LLMs use masked self-attention only.

### 4.3 Multi-head attention (MHA)
Split the model dim into `h` heads, each doing attention in a subspace, then concatenate and project. Multiple heads let the model attend to different relationship types (syntax, coreference, position) in parallel — a single head would average these together.

### 4.4 MHA → MQA → GQA (the KV-sharing spectrum)
The lever is the **inference-time KV-cache memory**, which scales with the number of K/V heads:
- **MHA** — every query head has its own K and V head. Best quality, biggest KV cache.
- **MQA (Multi-Query)** — all query heads share **one** K/V head. Slashes KV-cache size and memory bandwidth; small quality cost.
- **GQA (Grouped-Query)** — query heads split into `g` groups, each group shares a K/V head. Interpolates MHA (g = h) ↔ MQA (g = 1); the modern default (Llama 2/3 70B use it) because it recovers most MHA quality at near-MQA memory.

### 4.5 KV cache
During autoregressive generation, each new token's attention needs the K and V of all prior tokens. Recomputing them every step is O(n²) wasted work, so we **cache** past K/V and only compute the new token's. Cost: `2 · layers · kv_heads · seq_len · head_dim · batch · bytes` — which is *why* MQA/GQA (fewer kv_heads) and quantized caches matter, and why long context is expensive. This ties directly to your Phase 6 inference work.

### 4.6 FlashAttention
Standard attention materializes the full `n×n` scores matrix in slow GPU memory (HBM) — memory-bound and O(n²) memory. FlashAttention is an **IO-aware, exact** algorithm: it tiles Q/K/V into blocks, computes attention block-by-block in fast on-chip SRAM using an **online softmax** (running max/sum), and never writes the full matrix to HBM. Result: memory drops to ~O(n) and it's much faster by cutting HBM traffic. FlashAttention-2/3 improve parallelism and hardware utilization further.

### 4.7 The quadratic problem
Attention is **O(n²·d)** in sequence length — the fundamental scaling bottleneck and the motivation for KV-cache tricks, FlashAttention, sliding-window/sparse attention, and linear-attention research. Name this as *the* reason long context is hard.

---

## 5. The transformer architecture

### 5.1 The three shapes
- **Encoder-only (BERT)** — bidirectional; each token sees the whole sequence. Best for *understanding*: classification, NER, embeddings. Pretrained with **masked language modeling**.
- **Decoder-only (GPT/Llama)** — causal (each token sees only the past). Best for *generation*; pretrained with **next-token prediction**. **This shape won for general LLMs** — it's simpler, scales cleanly, and gives in-context learning "for free."
- **Encoder-decoder (T5, original Transformer)** — encoder reads input, decoder generates output attending to it. Natural for seq2seq (translation, summarization).

### 5.2 Anatomy of a decoder block
Each block = **masked multi-head self-attention** + **position-wise feedforward network (FFN)**, each wrapped in a **residual connection** and **LayerNorm** (Phase 3 parts, exactly). The FFN is two linear layers with a nonlinearity, expanding to ~4× the model dim and back — it's where much of the model's parametric knowledge lives. Modern models use **SwiGLU** (a gated GLU with Swish) instead of a plain GELU MLP.

### 5.3 Pre-LN vs Post-LN
The original put LayerNorm *after* the residual add (**post-LN**) — unstable at depth, needs learning-rate warmup. Modern transformers use **pre-LN** (normalize *before* each sublayer, inside the residual) — much more stable to train deep. A clean, commonly-asked detail. (RMSNorm often replaces LayerNorm in current models for efficiency.)

---

## 6. The training-regime taxonomy (know cold)

> Your roadmap says to know these distinctions cold — they're the highest-yield conceptual questions in LLM interviews. The confusion to avoid: these are *sequential stages with different data, objectives, and purposes*, not synonyms.

| Stage | Data | Objective | Purpose |
|---|---|---|---|
| **Pretraining** | Trillions of tokens of raw web/text | Self-supervised **next-token prediction** | Learn language, facts, reasoning priors. Most compute lives here. |
| **Continued / domain pretraining** | Large domain corpus (legal, code, bio) | Same next-token objective | Shift the base distribution toward a domain |
| **Supervised fine-tuning (SFT)** | Curated (input → desired output) pairs | Supervised next-token on the *response* | Teach a task or format |
| **Instruction tuning** | Diverse (instruction → response) pairs, many tasks | SFT, generalized | Make the model *follow instructions* / be a helpful assistant |
| **Preference alignment (RLHF / DPO / …)** | Human preference comparisons (A vs B) | Optimize toward preferred responses | Align tone, helpfulness, harmlessness; reduce bad outputs |

### 6.1 Pretraining
Self-supervised: the labels are the text itself (predict the next token). No human annotation, so it scales to internet-sized corpora — which is why the base model's broad competence comes from here. Output is a **base model** that completes text but doesn't reliably follow instructions.

### 6.2 SFT & instruction tuning
SFT continues training on high-quality (prompt, response) pairs, computing loss only on the response tokens. **Instruction tuning** is SFT at scale across many task types phrased as instructions — this is what turns a raw completer into something that answers questions and follows directions. The result is an "SFT model" / instruct model.

### 6.3 RLHF (the classic 3-step pipeline)
1. **SFT** — start from an instruction-tuned model.
2. **Reward model** — collect human rankings of response pairs; train a model to predict which response humans prefer.
3. **RL optimization (PPO)** — fine-tune the policy to maximize the reward model's score, with a **KL penalty** keeping it close to the SFT model (so it doesn't drift into reward-hacking gibberish). Aligns the model with human preferences on helpfulness/harmlessness/tone.

### 6.4 DPO and the newer alignment methods
**DPO (Direct Preference Optimization)** achieves the RLHF goal **without** training a separate reward model or running RL. It rewrites the RLHF objective into a simple classification-style loss directly on preference pairs (raise the log-prob of the preferred response, lower the rejected one, relative to a frozen reference model). Simpler, more stable, cheaper — now the common default for open models. Worth naming from the newer wave: **ORPO** (folds preference into SFT in one stage, no reference model), **KTO** (uses binary good/bad labels instead of pairs), **SimPO/IPO** (variants tweaking the objective).

**Interview framing:** *"RLHF uses a learned reward model + PPO with a KL constraint; DPO skips the reward model and RL loop by optimizing a preference-classification loss directly — same goal, far less machinery, more stable, which is why most open models now use DPO or its variants."*

---

## 7. Parameter-efficient fine-tuning: LoRA & QLoRA

> This leads directly into the project. The problem: full fine-tuning updates *all* weights — for a 7B model that's ~14GB+ of gradients/optimizer state beyond the weights, out of reach on a single consumer GPU, and you get a full copy of the model per task.

### 7.1 LoRA (Low-Rank Adaptation)
**Freeze the base weights.** For a weight matrix `W`, inject a trainable **low-rank** update `ΔW = B·A` where `A` is `(r × d)`, `B` is `(d × r)`, and rank `r ≪ d`. The layer computes `Wx + (α/r)·BAx`. Only `A` and `B` train — often <1% of parameters. Key details worth knowing:
- **Init:** `A` random, `B` zero → `ΔW = 0` at the start, so training begins from the exact base model.
- **Rank `r`** (8–64 typical) controls capacity; **`α`** scales the update (`α/r` is the effective scale).
- **Target modules:** usually the attention projections (`q_proj`, `v_proj`, often `k_proj`/`o_proj` and MLP layers too). More targets = more capacity, more memory.
- **Zero inference overhead:** `BA` can be **merged** into `W` after training, so serving is identical to the base model. And you can keep many small adapters (a few MB each) for different tasks over one shared base.

### 7.2 QLoRA (Quantized LoRA)
LoRA, but the **frozen base model is loaded in 4-bit** to slash memory, while the LoRA adapters train in higher precision (bf16). Three tricks make it work with negligible quality loss:
- **NF4 (4-bit NormalFloat)** — a 4-bit datatype information-theoretically suited to the ~normal distribution of neural-net weights.
- **Double quantization** — quantize the quantization constants too, saving a bit more memory.
- **Paged optimizers** — offload optimizer state to CPU on memory spikes to avoid OOM.
Net effect: fine-tune a 7B–13B model on a **single consumer GPU**. This is the standard practical fine-tuning recipe and exactly what your project uses.

### 7.3 The PEFT family (name the alternatives)
**Prefix/prompt tuning** (learn soft prompt vectors, freeze the model), **adapters** (small bottleneck layers inserted between transformer sublayers), **(IA)³** (learned scaling vectors). LoRA/QLoRA dominate in practice because of the zero-inference-overhead merge and strong quality.

**When to fine-tune at all vs. RAG/prompting (a key judgment question):** fine-tune to change *behavior/format/style* or teach a narrow skill; use **RAG** to inject *knowledge* that changes frequently (Phase 5). Fine-tuning bakes knowledge in statically and is the wrong tool for facts that update. Interviewers probe this constantly.

---

## 8. Scaling laws & emergent behavior

- **Scaling laws** — loss falls predictably as a power law in model size, data, and compute. **Chinchilla's** key finding: for a fixed compute budget, model size and training tokens should scale **roughly equally** (~20 tokens per parameter), and earlier models (GPT-3) were *undertrained* — too many parameters for too few tokens. This reframed the field toward smaller-but-longer-trained models.
- **In-context learning** — decoder-only LLMs perform new tasks from a few examples in the prompt (few-shot) with no weight updates — an emergent property of scale, and the mechanism behind prompting (Phase 5).
- **Emergent abilities** — some capabilities appear abruptly past a scale threshold; whether this is a real phase-change or an artifact of discontinuous metrics is genuinely debated. Present it as contested, not settled.

---

## 9. Evaluating LLMs

Just enough to bridge to Phase 5's eval-heavy focus:
- **Perplexity** = `exp(cross-entropy)` on held-out text; lower = the model predicts the text better. Good for pretraining progress, weak as a downstream-quality proxy.
- **Benchmark suites** — MMLU (knowledge), GSM8K/MATH (reasoning), HumanEval (code), HELM/LM-Eval-Harness (aggregate). Useful but gameable: **contamination** (benchmark data leaking into pretraining) and overfitting to leaderboards make single scores unreliable.
- **LLM-as-judge & human eval** — for open-ended generation; the rigorous version (with its own biases and mitigations) is a Phase 5 topic. The theme to carry forward: *measured* evaluation over vibes.

---

## 10. The Phase 4 project (LoRA/QLoRA fine-tune)

**Goal (from your roadmap):** fine-tune a small open model with LoRA/QLoRA on a custom task and **document the full pipeline**. The documented, reproducible pipeline is the deliverable — it's a strong portfolio piece and a ready STAR story.

### 10.1 The pipeline
1. **Task & data** — pick a concrete task (domain Q&A, structured extraction, a specific style/format). Build a clean instruction dataset with a consistent **chat template** and correct special tokens; split train/val. Data quality dominates outcome.
2. **Base model** — a small open instruct model (e.g. a 3B–8B Llama/Qwen/Mistral-class model). Note license and context length.
3. **QLoRA config** — 4-bit NF4 base, LoRA on attention (± MLP) projections, pick `r`/`α`, learning rate, epochs. Use the standard tooling (`transformers` + `peft` + `bitsandbytes`, or `trl`'s `SFTTrainer`).
4. **Train** — SFT loss on response tokens only; watch train vs val loss for overfitting (Phases 2–3 discipline applies unchanged); use early stopping / best-checkpoint.
5. **Evaluate honestly** — a held-out test set with task-appropriate metrics, plus qualitative spot-checks and a comparison **against the base model** (does fine-tuning actually help, and where does it regress?).
6. **Merge & serve** — optionally merge the adapter for zero-overhead inference; note the adapter is only a few MB (the multi-task advantage).

### 10.2 What "done well" looks like
Reproducible config + data card; a clear base-vs-fine-tuned comparison with real metrics (not vibes); an honest note on what improved and what regressed; and a stated rationale for **why fine-tuning was the right tool here vs. RAG/prompting**. That last point is what elevates it from "I ran a script" to "I made an engineering decision."

---

## 11. Consolidated interview Q&A

**Q1. Why subword tokenization over word- or character-level?**
Word-level has huge vocabs and OOV failures; character-level makes sequences very long and forces the model to learn word structure from scratch. Subword (BPE/WordPiece/Unigram) keeps common words whole, splits rare ones into reusable pieces, eliminates OOV, and balances vocab size against sequence length.

**Q2. Walk through BPE.**
Start from characters/bytes, repeatedly count adjacent pairs and merge the most frequent into a new token, recording each merge, until the vocab target is hit. Encoding applies the learned merges in order. Byte-level BPE runs on bytes so it never hits an unknown character.

**Q3. Why do LLMs struggle to spell or count letters in a word?**
They see tokens, not characters — a word may be one token, so per-character operations aren't directly represented. This is a tokenization artifact, not a reasoning failure per se.

**Q4. Why does attention need positional encoding, and why is RoPE preferred?**
Self-attention is permutation-invariant, so word order would be lost without position info. RoPE rotates Q and K by position-dependent angles so their dot product depends on relative offset — giving relative-position behavior efficiently and extrapolating to longer contexts better than learned absolute embeddings.

**Q5. Why scale dot products by √d_k?**
Without it, dot-product variance grows with head dimension, saturating the softmax and killing gradients. Dividing by √d_k keeps the logits well-scaled and training stable.

**Q6. MHA vs MQA vs GQA — what's the trade-off?**
It's KV-cache memory vs quality. MHA: one K/V per query head (best quality, largest cache). MQA: all query heads share one K/V (tiny cache, small quality hit). GQA: groups of query heads share K/V, interpolating between them — the modern default because it keeps most MHA quality at near-MQA memory.

**Q7. What is the KV cache and why does it matter?**
During generation, we cache past tokens' keys and values so each step only computes the new token's, avoiding O(n²) recomputation. Its size scales with layers × kv-heads × sequence length × head-dim, which is why GQA/MQA and quantized caches matter and why long context is memory-expensive.

**Q8. What problem does FlashAttention solve?**
Standard attention writes the full n×n score matrix to slow GPU memory (memory-bound, O(n²) memory). FlashAttention tiles the computation, uses an online softmax, and keeps blocks in fast SRAM, never materializing the full matrix — exact results, ~O(n) memory, much faster via reduced HBM traffic.

**Q9. Why did decoder-only architectures win for LLMs?**
They're simpler, scale cleanly with next-token pretraining, and exhibit strong in-context/few-shot learning. Encoder-only (BERT) suits understanding tasks; encoder-decoder suits seq2seq; but for general generative assistants, decoder-only is the sweet spot.

**Q10. Distinguish pretraining, SFT, instruction tuning, and RLHF/DPO.**
Pretraining: self-supervised next-token prediction on massive raw text → broad competence, but only completes text. SFT: supervised training on curated input→output pairs → teaches tasks/format. Instruction tuning: SFT across many instruction→response tasks → makes it follow instructions. RLHF/DPO: align to human *preferences* — RLHF via a reward model + PPO with a KL penalty; DPO directly via a preference-classification loss, no reward model or RL.

**Q11. RLHF vs DPO?**
RLHF trains a reward model on human comparisons then optimizes the policy with PPO (KL-constrained). DPO reformulates the same objective as a direct loss on preference pairs against a frozen reference — no reward model, no RL loop — so it's simpler and more stable, now common for open models.

**Q12. How does LoRA work and why is it efficient?**
Freeze base weights; add a trainable low-rank update ΔW = BA (rank r ≪ d) to chosen layers, scaled by α/r, with B initialized to zero so training starts from the base model. Only A and B train (<1% of params). BA can be merged into W at inference for zero overhead, and small per-task adapters share one base.

**Q13. What does QLoRA add?**
It loads the frozen base in 4-bit (NF4) while training the LoRA adapters in bf16, plus double quantization and paged optimizers. This cuts memory enough to fine-tune 7B–13B models on a single consumer GPU with minimal quality loss.

**Q14. Fine-tuning vs RAG vs prompting — when each?**
Prompting first (cheapest). RAG when the model needs *knowledge* that changes or is proprietary — inject it at inference. Fine-tuning when you need to change *behavior, format, or style* or teach a narrow skill. Don't fine-tune to add facts that update — that's RAG's job.

**Q15. What did the Chinchilla scaling result show?**
For a fixed compute budget, model size and training tokens should scale roughly equally (~20 tokens/param); prior large models were undertrained. It shifted the field toward smaller models trained on more data.

---

## 12. Drills

**Tokenization & embeddings (the gaps — do these)**
1. Implement BPE training (merge loop) on a small corpus from scratch; encode a new string with your merges.
2. Take a real tokenizer (`tiktoken`/HF) and show how word count ≠ token count; test non-English text and code, and the "strawberry" letter-count failure.
3. Compute cosine similarity between embeddings of related vs unrelated words/sentences; confirm the geometry.

**Positional encoding (gap)**
4. Implement sinusoidal encoding and plot the frequency bands.
5. Implement RoPE for a single head; verify that `q·k` depends only on the relative offset by shifting both positions equally.

**Attention (articulation — practice saying, then verify)**
6. Implement scaled dot-product + causal masking in ~20 lines; confirm the mask zeros future positions.
7. Implement a KV cache for greedy generation and measure the speedup vs recomputing each step.
8. Convert an MHA implementation to GQA by sharing K/V across head groups; count the KV-cache memory saved.

**Training regimes & PEFT**
9. Write the DPO loss from the preference-pair formulation and explain each term (chosen, rejected, reference).
10. Fine-tune a small model with QLoRA (`peft` + `bitsandbytes`/`trl`); compare base vs fine-tuned on a held-out set and inspect regressions.
11. Sweep LoRA rank `r` and target modules; plot the capacity/quality/memory trade-off.

---

## 13. One-page cheatsheet

**Tokenization**
- Subword wins: BPE (frequency merges, byte-level = no UNK), WordPiece (likelihood, BERT), Unigram/SentencePiece (probabilistic, language-agnostic).
- Tokens ≠ words (~0.75 w/token EN); explains cost, context budget, and character-task failures. Mind special/chat tokens.

**Embeddings** — learned lookup `(vocab × d_model)`, often tied to the LM head; contextual (transformer) not static (word2vec); similarity via cosine (→ RAG).

**Positional encoding** — attention is permutation-invariant. Sinusoidal → learned absolute (no extrapolation) → relative → **RoPE** (rotate Q/K, relative via absolute rotations, default) / ALiBi (distance bias). Extend context via PI/NTK/YaRN.

**Attention** — `softmax(QKᵀ/√d_k)V`; √d_k prevents softmax saturation. MHA→MQA→GQA trade KV-cache memory for quality (GQA = modern default). KV cache avoids O(n²) recompute; size ∝ layers·kv_heads·seq·head_dim. FlashAttention = tiled, online-softmax, SRAM, exact, ~O(n) memory. Attention is O(n²) — the scaling bottleneck.

**Architecture** — encoder-only (BERT, MLM, understanding), decoder-only (GPT/Llama, next-token, generation — won for LLMs), encoder-decoder (T5, seq2seq). Block = masked MHA + FFN, each with residual + norm. Pre-LN (stable) over post-LN; SwiGLU FFN, RMSNorm common now.

**Training regimes (know cold)** — Pretraining (self-supervised next-token, massive, broad competence) → SFT (supervised pairs, task/format) → instruction tuning (follow instructions) → alignment: RLHF (reward model + PPO + KL) or DPO (direct preference loss, no reward model/RL).

**PEFT** — LoRA: frozen base + trainable low-rank ΔW=BA (B init 0), <1% params, mergeable (zero inference overhead), tiny per-task adapters. QLoRA: 4-bit NF4 base + double quant + paged optimizers → fine-tune 7–13B on one GPU. Fine-tune for behavior/format; RAG for knowledge.

**Scaling** — Chinchilla: scale params & tokens together (~20 tok/param); in-context/few-shot learning is emergent; "emergent abilities" abruptness is debated.

**Eval** — perplexity = exp(CE) (weak proxy); benchmarks (MMLU/GSM8K/HumanEval) are gameable + contamination-prone; prefer measured, task-specific eval (→ Phase 5).

---

*End of Phase 4 — the transformer stack is now formalized around your existing strengths. Phase 5 (LLM Engineering & GenAI Systems) is also fast-track for you (RAG, LangGraph, agents already in your portfolio), so I'll weight it toward breadth, edge cases, and the eval rigor that most candidates skip — chunking/hybrid-search/re-ranking with *measured* retrieval quality, agent failure modes and guardrails, and building an actual eval harness rather than vibes-based testing.*
