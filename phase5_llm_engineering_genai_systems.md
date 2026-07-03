# Phase 5 — LLM Engineering & GenAI Systems

> **Scope:** the applied LLM stack — prompting patterns, structured output & tool calling, retrieval-augmented generation end to end, agents, vector-DB/embedding infrastructure, and the production concerns that surround them — with **evaluation rigor** as the throughline.
>
> **How this phase is weighted (per your roadmap — fast-track):** you've already shipped RAG pipelines, LangGraph, and agent frameworks. So this doc isn't "what is RAG"; it's **breadth, edge cases, and measured evaluation** — the things that separate "it works on my three test queries" from "I can prove it works and catch regressions." Your roadmap explicitly names the **eval harness** as the strong portfolio differentiator most candidates skip, so §4 (RAG eval) and §5.6 (agent eval) are the heart of this phase — treat them as the main event, not an appendix.
>
> **Prereqs:** Phase 4 embeddings (retrieval = cosine geometry), tokenization (context budgeting), and the fine-tune-vs-RAG judgment.
>
> **How to use:** skim the parts you've built; slow down on the eval sections and the failure-mode/guardrail catalogs — those are where interview depth and real production value live.

---

## Table of Contents
1. [Prompting patterns & decoding](#1-prompting-patterns--decoding)
2. [Structured output & tool calling](#2-structured-output--tool-calling)
3. [RAG — the full pipeline](#3-rag--the-full-pipeline)
4. [RAG evaluation (the differentiator)](#4-rag-evaluation-the-differentiator)
5. [Agents](#5-agents)
6. [Vector DBs, embeddings & infra trade-offs](#6-vector-dbs-embeddings--infra-trade-offs)
7. [Production concerns](#7-production-concerns)
8. [The Phase 5 project (eval-harnessed RAG/agent)](#8-the-phase-5-project-eval-harnessed-ragagent)
9. [Consolidated interview Q&A](#9-consolidated-interview-qa)
10. [Drills](#10-drills)
11. [One-page cheatsheet](#11-one-page-cheatsheet)

---

## 1. Prompting patterns & decoding

### 1.1 The pattern ladder
- **Zero-shot** — just the instruction. **Few-shot** — include worked examples in the prompt (in-context learning from Phase 4); demonstrations set format and disambiguate the task.
- **Chain-of-Thought (CoT)** — "think step by step" elicits intermediate reasoning; helps multi-step problems, costs tokens/latency. **Self-consistency** — sample several CoT paths, take the majority answer; trades cost for accuracy.
- **ReAct** — interleave *reasoning* and *acting* (tool calls); the backbone of most agents (§5).
- **Structured decomposition** — split a hard task into sub-prompts (extract → reason → format), each simpler and more reliable than one mega-prompt.

### 1.2 Decoding parameters (know what each knob does)
- **Temperature** — scales the logits; 0 ≈ deterministic/greedy, higher = more diverse/creative. Low for extraction/code, higher for brainstorming.
- **Top-p (nucleus)** — sample from the smallest set of tokens whose cumulative probability ≥ p. **Top-k** — sample from the k highest-probability tokens. Usually tune one, not both.
- **Frequency/presence penalties** — discourage repetition / encourage novelty.
- **Max tokens / stop sequences** — bound output length and cost.

### 1.3 Edge cases & prompt security
- **Prompt injection** — untrusted input (a user message, or *retrieved content* in RAG) contains instructions that hijack the model. This is the #1 LLM security concern and it's *unsolved*; mitigations: separate trusted instructions from untrusted data, input/output filtering, least-privilege tools, and never letting retrieved text carry authority. (Directly relevant to RAG — a poisoned document is an injection vector.)
- **Instruction hierarchy** — system > developer > user > tool/retrieved content; design prompts so lower-trust content can't override higher-trust instructions.
- **Sensitivity to formatting/order** — few-shot example order, delimiters, and whitespace change outputs; hence the need to *evaluate*, not eyeball.

---

## 2. Structured output & tool calling

### 2.1 Getting reliable structure
Free-text output is unparseable at scale. Options, increasing in reliability:
- **Prompt-and-parse** — ask for JSON, parse, retry on failure. Brittle.
- **JSON mode** — provider guarantees syntactically valid JSON.
- **Schema-constrained / grammar-constrained decoding** — mask the token distribution so only tokens valid under a schema/grammar can be emitted (Outlines, guidance, provider "structured outputs"). Guarantees the shape *by construction* — the robust choice.

### 2.2 Tool / function calling mechanics
The loop: you expose tools as **JSON schemas** → the model emits a structured **call** (name + arguments) → your code **executes** it → you feed the **result** back → the model continues. Modern models support **parallel tool calls**. This is the primitive under agents.

### 2.3 Reliability & edge cases
- **Validate arguments** against the schema before executing; models hallucinate fields or wrong types.
- **Handle tool failures** — timeouts, errors, empty results — and feed a structured error back so the model can recover rather than crash.
- **Guard side-effects** — never let a hallucinated call trigger an irreversible action without validation/confirmation (Phase 5.5 guardrails).
- **Schema drift** — keep tool schemas and executors in sync; a mismatch fails silently.

---

## 3. RAG — the full pipeline

> RAG injects external knowledge at inference so the model can answer with current/proprietary facts and cite sources — the right tool when knowledge changes (vs fine-tuning, which bakes behavior in; Phase 4 callback). Below is the whole pipeline with the design decisions and their trade-offs.

### 3.1 Ingestion & chunking
Load → parse → clean → **chunk** → embed → index. **Chunking is the most under-appreciated lever** — retrieval can only return what a chunk contains:
| Strategy | Idea | When |
|---|---|---|
| Fixed-size | N tokens, fixed overlap | simple baseline |
| Recursive | split on structure (paragraphs → sentences) to a size target | good default |
| Semantic | split where embedding similarity drops (topic boundaries) | coherent chunks, costlier |
| Structural | split on document structure (headings, tables, code blocks) | structured docs |
| Sentence-window / parent-document | embed small units, return the surrounding larger context | precision + enough context |

**Chunk size/overlap trade-off:** small chunks → precise retrieval but fragmented context; large chunks → more context but diluted embeddings and wasted tokens. Overlap avoids splitting an answer across a boundary. Tune these *empirically against your eval set* (§4) — there's no universal number.

### 3.2 Embeddings for retrieval
- **Model selection** — check MTEB for your task/domain, but *validate on your own data*. Factors: retrieval quality, **dimension** (memory/latency), max input length, domain/multilingual fit, and cost (API vs self-hosted).
- **Bi-encoder** (retrieval) — encodes query and docs *separately* into vectors; fast, precomputable. **Cross-encoder** (re-ranking) — encodes query+doc *together* for a precise relevance score; accurate but too slow to run over the whole corpus, so used only on the top-k (§3.4).

### 3.3 Vector stores & indexing
- **Stores:** pgvector (Postgres-native, great when you already run Postgres), Pinecone/Weaviate/Qdrant/Milvus (managed/dedicated), Chroma (local/dev), FAISS (library).
- **ANN indexes** (exact search is O(N) — too slow at scale):
  - **HNSW** — graph-based; excellent recall/latency, higher memory. The common default.
  - **IVF** — cluster then probe `nprobe` clusters; tune recall vs speed.
  - **PQ (product quantization)** — compress vectors to save memory, at a recall cost. Often combined (IVF-PQ).
  - The universal trade-off: **recall ↔ latency ↔ memory**. You pick a point via index params (e.g. HNSW `ef_search`).
- **Metadata filtering** — filter by source/date/permissions alongside vector search; essential for access control and freshness.

### 3.4 Retrieval strategies (where quality is won)
- **Dense** (embeddings) captures semantics; **sparse** (BM25) captures exact keywords/rare terms/IDs. Each fails where the other shines.
- **Hybrid search** — run both and fuse, typically with **Reciprocal Rank Fusion (RRF)** (sum of `1/(k+rank)` across lists). Usually beats either alone — a strong, cheap win.
- **Re-ranking** — retrieve a broad top-k with the fast bi-encoder, then reorder with a **cross-encoder** (or a rerank API). Big precision boost on the final context.
- **Query transformation** — **rewriting** (clean up conversational queries), **multi-query** (generate several phrasings, union results), **decomposition** (split complex questions), and **HyDE** (generate a hypothetical answer, embed *that* to retrieve). These fix the "query and document are worded differently" gap.
- **MMR** — trade relevance for diversity to avoid k near-duplicate chunks.

### 3.5 Generation
Assemble retrieved chunks into the prompt with clear delimiters and **citation instructions**; generate grounded in that context. Watch two things: **context-window budgeting** (Phase 4 tokens — too many chunks waste money and dilute), and **"lost in the middle"** — models attend best to the start and end of long contexts, so ordering matters (put the strongest chunks at the edges, or keep context tight via re-ranking).

### 3.6 Advanced patterns (breadth to name)
**Parent-document / small-to-big** (embed small, return large), **contextual retrieval** (prepend LLM-generated chunk context before embedding — meaningfully improves retrieval), **GraphRAG** (retrieve over a knowledge graph for multi-hop), **agentic RAG** (an agent decides when/what to retrieve), and self-correcting variants (**Self-RAG**, **CRAG**) that grade retrieved context and re-retrieve if it's weak.

---

## 4. RAG evaluation (the differentiator)

> **This is the section your roadmap says most candidates skip — so it's your edge.** "It works" on a handful of queries is not evaluation. Rigorous RAG eval is *component-wise* and *measured*, so you can localize failures and catch regressions.

### 4.1 Why vibes fail
A single end-to-end "looks good" hides *where* it's failing and can't detect regressions when you change a chunk size, an embedding model, or a prompt. You need (a) a **golden dataset**, (b) **separate retrieval and generation metrics**, and (c) a **repeatable harness** you can run in CI.

### 4.2 Build the golden set
A set of representative questions with, ideally, the **relevant source chunks** and **reference answers**. Sources: hand-curate from real/expected queries, mine logs, or **generate synthetically** (prompt an LLM to create Q&A pairs from your documents) then human-review. Cover the hard cases: multi-hop, no-answer-exists (should abstain), ambiguous, and adversarial/injection queries.

### 4.3 Retrieval metrics (is the right context being fetched?)
Evaluate the retriever *independently* of the generator:
- **Hit rate @k** — did any relevant chunk appear in the top-k? (Coarse but useful.)
- **Recall @k** — fraction of all relevant chunks retrieved. **Precision @k** — fraction of retrieved chunks that are relevant.
- **MRR** — mean reciprocal rank of the first relevant chunk (rewards ranking it high).
- **NDCG** — position-discounted, supports graded relevance; the rigorous ranking metric.
- **Context precision / context recall** (RAGAS-style) — precision: are the relevant chunks ranked above irrelevant ones; recall: did retrieval cover everything needed to answer (needs ground truth).
If retrieval recall is low, no amount of prompt tuning saves you — **fix retrieval first.**

### 4.4 Generation metrics (given context, is the answer good?)
- **Faithfulness / groundedness** — is every claim supported by the retrieved context (i.e., no hallucination)? The most important RAG-specific metric.
- **Answer relevance** — does the answer address the question?
- **Answer correctness** — vs a reference answer (when you have one).
- **Context utilization** — did it actually use the retrieved context or ignore it?

### 4.5 How to measure them
- **RAGAS / similar frameworks** operationalize faithfulness, answer relevancy, context precision/recall — many via **LLM-as-judge**.
- **LLM-as-judge** — a strong model scores outputs against a rubric. Powerful and scalable, but has known **biases** (position bias, verbosity/length bias, self-preference); mitigate with randomized order, clear rubrics, pairwise comparison, and periodic human calibration. Don't treat judge scores as ground truth — treat them as a *tracked signal*.
- **Deterministic checks** where possible — exact match, regex, JSON-schema validity, citation-presence — cheaper and unbiased; use them wherever the task allows.

### 4.6 Component-wise debugging (the practical payoff)
Split the failure: **retrieval failure** (relevant chunk not in context → fix chunking/embeddings/hybrid/re-ranking) vs **generation failure** (context was there but the answer is wrong/unfaithful → fix prompt/model/citation). This decomposition is *why* you separate metrics — it tells you which knob to turn. It's also a great interview answer to "your RAG gives wrong answers — how do you debug?"

### 4.7 Regression testing / CI
Wire the harness into CI: every change to chunking, embedding model, prompt, or `k` re-runs the golden set and flags metric regressions before they ship. **This is the portfolio differentiator** — showing a dashboard of retrieval/generation metrics over commits signals real engineering maturity.

---

## 5. Agents

### 5.1 What an agent actually is
An agent = **LLM + tools + a loop + memory**. The loop (often **ReAct**): observe state → reason → choose an action (tool call) → execute → observe result → repeat until a stop condition. The LLM is the controller; tools give it capabilities beyond text.

### 5.2 Planning & routing
- **Planning** — decompose a goal into steps (plan-then-execute) or interleave planning with acting (ReAct). Explicit plans help complex tasks but can be brittle if the plan is wrong up front.
- **Routing** — classify the query and dispatch to the right tool, sub-agent, or model (cheap model for easy queries, strong model for hard ones — a cost lever, Phase 6). Routing is often the highest-ROI "agentic" pattern and much simpler than a full agent.

### 5.3 Single vs multi-agent
Multi-agent (a supervisor delegating to specialists, or hierarchical/collaborative setups) can help when subtasks are genuinely distinct and benefit from focused prompts/tools. But it **adds latency, cost, and failure surface**, and errors compound across hops. **Default to the simplest thing that works** — often a single well-scoped agent or even just routing + RAG. **LangGraph** frames agents as an explicit **state machine/graph** (nodes = steps, edges = transitions, shared state) — more controllable and debuggable than free-form loops, which is exactly why it's useful for production.

### 5.4 Memory
- **Short-term** — the conversation/context window (bounded by tokens).
- **Long-term** — vector store or summaries retrieved as needed (RAG over past interactions).
- **Working/scratchpad** — intermediate results within a task.
Memory design is mostly context-budget management: what to keep, summarize, or retrieve.

### 5.5 Failure modes & guardrails (edge cases — the depth here matters)
**Failure modes to name:**
- **Infinite/looping** behavior (repeating the same action) → cap max iterations.
- **Tool errors** cascading → structured error handling + retries with backoff.
- **Hallucinated tools/arguments** → validate against schema/allowlist before executing.
- **Context overflow** across a long trajectory → summarize/prune.
- **Compounding errors** — a wrong early step derails everything downstream (agents are only as reliable as `per-step-accuracy ^ num-steps`, so long chains degrade fast).
- **Cost/latency blowup** — unbounded tool calls or model calls → budget caps.
- **Prompt injection via tool output / retrieved content** → treat all external content as untrusted.

**Guardrails:**
- **Input/output validation** (schemas, content filters, PII detection/redaction).
- **Tool allowlists + least privilege**; **sandbox** side-effecting or code-executing tools.
- **Max-iteration / cost / time budgets**; **human-in-the-loop** approval for irreversible or high-risk actions.
- **Fallbacks** — deterministic path or graceful "I can't do that" when the agent fails.

### 5.6 Agent evaluation
Harder than RAG because behavior is multi-step. Measure: **task success/completion rate** (did it achieve the goal), **tool-use accuracy** (right tool, right args), **trajectory quality** (efficient vs wandering; step count/cost), and **safety** (did any guardrail trip). Build task suites with known-correct outcomes and evaluate the whole trajectory, not just the final answer. Same principle as §4: **measured, not vibes.**

---

## 6. Vector DBs, embeddings & infra trade-offs

**Vector-DB selection** — data scale, latency/throughput SLOs, filtering needs, managed vs self-hosted, and whether you can avoid a new system entirely (pgvector if you're already on Postgres). Match the ANN index to your recall/latency/memory point (§3.3).

**Embedding cost/latency** — API embeddings are simple but cost per token and add network latency; self-hosted saves money at scale but needs infra. **Cache embeddings** for repeated/static content and **batch** embedding calls. Higher-dimension embeddings cost more memory and search time for often-marginal quality — validate the trade-off on your data.

**Cost/latency levers across the stack** (bridge to Phase 6): smaller/cheaper models where quality allows, routing, caching (including **semantic caching** — serve cached answers for embedding-similar queries), tighter context via re-ranking, and streaming for perceived latency.

---

## 7. Production concerns

Enough to bridge into Phases 6–7:
- **Latency** — stream tokens for perceived speed; parallelize retrieval and independent tool calls; keep context tight.
- **Cost** — token accounting per request, model routing, caching, prompt-length discipline. LLM cost is a first-class design constraint, not an afterthought.
- **Reliability** — retries with backoff, timeouts, **fallback models/paths**, circuit breakers for flaky providers.
- **Observability** — **tracing** every step (prompt, retrieved chunks, tool calls, tokens, latency, cost) with tools like LangSmith/Langfuse/OpenTelemetry. You cannot debug or improve what you don't trace — this is the runtime complement to the offline eval harness (§4).
- **Prompt & config versioning** — treat prompts, chunking params, and model versions as versioned artifacts so you can tie metric changes to changes (Phase 7 MLOps).

---

## 8. The Phase 5 project (eval-harnessed RAG/agent)

**Goal (from your roadmap):** a production-grade RAG or agent system with an **actual eval harness** — measured, not vibes. The harness *is* the differentiator; the system is the vehicle for it.

### 8.1 Build spec
1. **The system** — a RAG pipeline (ingestion → hybrid retrieval → re-ranking → grounded generation with citations) or a scoped agent. Solid but not the point.
2. **The golden eval set** — representative + hard cases (multi-hop, no-answer/abstain, adversarial/injection), with relevant chunks and reference answers where feasible.
3. **The harness** — separate **retrieval metrics** (recall@k, MRR/NDCG, context precision/recall) and **generation metrics** (faithfulness, answer relevance/correctness), mixing deterministic checks with LLM-as-judge (with bias mitigations).
4. **Component-wise reporting** — a dashboard that localizes failures to retrieval vs generation.
5. **Regression/CI** — re-run the harness on every config change; flag regressions.
6. **Observability** — trace requests (chunks, tokens, latency, cost) so offline metrics tie to live behavior.
7. **Guardrails** (if agentic) — max iterations, tool allowlist, output validation.

### 8.2 What "done well" looks like
A metrics dashboard over commits, an ablation ("hybrid + re-ranking lifted recall@5 from X to Y; faithfulness from A to B"), documented failure analysis split by component, and a note on cost/latency trade-offs. This is exactly the "measured retrieval quality, not vibes-based testing" your roadmap flags — and it becomes a standout Phase 9 STAR story ("built the eval harness that caught a 12-point faithfulness regression before release").

---

## 9. Consolidated interview Q&A

**Q1. When RAG vs fine-tuning vs prompting?**
Prompting first (cheapest). RAG for *knowledge* that's proprietary or changes over time — injected at inference with citations. Fine-tuning for *behavior/format/style* or a narrow skill. Don't fine-tune facts that update; don't RAG a formatting change.

**Q2. Walk through a production RAG pipeline.**
Ingest → clean → chunk → embed → index; at query time: (optional) query transform → hybrid retrieve (dense + BM25, RRF) → re-rank top-k with a cross-encoder → assemble tight, cited context → generate grounded → evaluate. Each stage is tuned against an eval set.

**Q3. How do you choose a chunking strategy and size?**
There's no universal number — tune empirically against retrieval metrics. Recursive/structural splitting is a good default; small-to-big (embed small, return parent) balances precision and context. Small chunks = precise but fragmented; large = more context but diluted embeddings.

**Q4. Dense vs sparse vs hybrid retrieval?**
Dense (embeddings) captures semantics; sparse (BM25) captures exact keywords/rare terms/IDs. Hybrid fuses both (RRF) and usually beats either — cheap, high-ROI.

**Q5. Bi-encoder vs cross-encoder — where does each go?**
Bi-encoder encodes query and docs separately → fast, precomputable → used for first-stage retrieval. Cross-encoder encodes query+doc together → accurate but slow → used to re-rank the top-k.

**Q6. Your RAG gives wrong answers. How do you debug?**
Decompose: check retrieval metrics first (was the relevant chunk retrieved?). If not → fix chunking/embeddings/hybrid/re-ranking. If yes but the answer is wrong → generation failure → fix prompt/citation/model, check faithfulness. Component-wise metrics localize the fault.

**Q7. How do you evaluate a RAG system rigorously?**
A golden set + separated retrieval metrics (recall@k, MRR, NDCG, context precision/recall) and generation metrics (faithfulness, answer relevance/correctness) via RAGAS/LLM-as-judge plus deterministic checks, run as a CI harness to catch regressions. Not end-to-end vibes.

**Q8. LLM-as-judge — benefits and pitfalls?**
Scalable, flexible scoring against rubrics. Pitfalls: position, verbosity, and self-preference biases. Mitigate with randomized order, clear rubrics, pairwise comparison, and human calibration; track it as a signal, not ground truth.

**Q9. What is "lost in the middle" and how do you handle it?**
LLMs attend best to the start and end of long contexts, worse to the middle. Handle by keeping context tight (re-rank to fewer, better chunks) and ordering the strongest chunks at the edges.

**Q10. What is prompt injection and how do you defend RAG against it?**
Untrusted input (including retrieved documents) injects instructions that hijack the model. Defenses: treat all external/retrieved content as untrusted data (not instructions), enforce an instruction hierarchy, filter inputs/outputs, and give tools least privilege. It's a mitigated, not solved, problem.

**Q11. When do you use a multi-agent system, and what are the risks?**
When subtasks are genuinely distinct and benefit from focused tools/prompts. Risks: added latency/cost, larger failure surface, and compounding errors across hops. Default to the simplest design (routing + single agent) that meets the need.

**Q12. What are the main agent failure modes and guardrails?**
Failures: infinite loops, cascading tool errors, hallucinated tools/args, context overflow, compounding errors, cost blowup, injection via tool output. Guardrails: max iterations, schema/allowlist validation, sandboxing, cost/time budgets, human-in-the-loop for risky actions, fallbacks.

**Q13. How do you pick an embedding model and vector index?**
Embedding: validate on *your* data (MTEB as a starting point), weigh quality vs dimension/latency/cost and domain/language fit. Index: match the recall/latency/memory point — HNSW for strong recall/latency (more memory), IVF/PQ to save memory at some recall cost.

**Q14. How do you control LLM app cost and latency?**
Model routing (cheap model for easy queries), caching including semantic caching, tight context via re-ranking, batching embeddings, streaming for perceived latency, and token accounting per request. Cost is a design constraint from day one.

**Q15. How do you evaluate an agent (vs a RAG pipeline)?**
Measure task completion rate, tool-use accuracy (right tool + args), trajectory efficiency (steps/cost), and safety (guardrail trips), over a task suite with known outcomes — evaluating the whole trajectory, not just the final output.

---

## 10. Drills

**Retrieval & RAG**
1. Build a hybrid retriever (dense + BM25 fused with RRF) and measure recall@k against a naive dense-only baseline on a golden set.
2. Add a cross-encoder re-ranker over the top-k; measure the precision/NDCG lift and the added latency.
3. Ablate chunk size and overlap; plot retrieval recall vs chunk size to find the empirical sweet spot.
4. Implement HyDE and multi-query retrieval; measure the recall gain on queries worded differently from the source.

**Evaluation (the differentiator — do these thoroughly)**
5. Generate a synthetic golden set from your documents, then human-review it for quality.
6. Implement retrieval metrics (recall@k, MRR, NDCG) and generation metrics (faithfulness, answer relevance) — the latter via LLM-as-judge with randomized order.
7. Wire the harness into a CI script; deliberately regress a config (e.g. drop re-ranking) and confirm the metrics catch it.
8. Do a component-wise failure analysis on 20 wrong answers, labeling each as retrieval vs generation failure.

**Agents & production**
9. Build a ReAct agent with a tool allowlist, max-iteration cap, and schema validation; force each failure mode and confirm the guardrail fires.
10. Add tracing (LangSmith/Langfuse) to log chunks, tool calls, tokens, latency, and cost per request; inspect a full trajectory.
11. Implement semantic caching and measure the cost/latency reduction on a repeated-query workload.

---

## 11. One-page cheatsheet

**Prompting/decoding** — zero/few-shot, CoT, self-consistency, ReAct, decomposition. Temperature (randomness), top-p/top-k (sampling set), penalties, max tokens. Prompt injection is the top unsolved risk — separate trusted instructions from untrusted data.

**Structured output/tools** — grammar/schema-constrained decoding > JSON mode > prompt-and-parse. Tool loop: schema → model call → execute → feed back. Always validate args; handle tool failures; guard side-effects.

**RAG pipeline** — ingest→clean→**chunk**→embed→index; query→(transform)→hybrid retrieve (dense+BM25, RRF)→**re-rank** (cross-encoder)→cited generation. Chunking is the key lever (tune empirically). Bi-encoder retrieves, cross-encoder re-ranks. Index: HNSW (recall/latency, more memory), IVF/PQ (memory-saving). Mind context budget + lost-in-the-middle.

**RAG eval (the differentiator)** — golden set + **separate** retrieval (recall@k, MRR, NDCG, context precision/recall) and generation (faithfulness, answer relevance/correctness) metrics via RAGAS/LLM-as-judge (+ deterministic checks). Fix retrieval before generation. Run in CI to catch regressions. LLM-judge has position/verbosity/self-preference bias — mitigate + calibrate.

**Agents** — LLM + tools + loop (ReAct) + memory. Routing is high-ROI and simple; multi-agent adds latency/cost/failure surface — keep it simple. LangGraph = state-machine control. Failure modes: loops, tool errors, hallucinated calls, context overflow, compounding errors, cost blowup, injection. Guardrails: max iterations, allowlists, sandboxing, budgets, human-in-the-loop, fallbacks. Eval trajectories, not just outputs.

**Infra/production** — pick vector DB by scale/latency/filtering (pgvector if already on Postgres). Cache + batch embeddings. Cost/latency levers: routing, semantic caching, tight context, streaming. **Trace everything** (chunks, tools, tokens, latency, cost); version prompts/configs. Cost is a design constraint from day one.

---

*End of Phase 5. Phase 6 (LLM Systems & Inference Optimization) is also fast-track for you (quantization, KV-cache internals, speculative decoding already studied), so I'll weight it toward the gaps your roadmap names: batching strategies, serving frameworks (vLLM/TGI), throughput-vs-latency trade-offs, and model routing/cascading for cost control — plus the "benchmark the same model under multiple serving configs" project that maps directly to LLM-systems interview rounds.*
