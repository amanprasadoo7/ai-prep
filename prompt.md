# AI Development Mastery — Master Prompt + Roadmap

Two parts here:
1. **The reusable prompt** — paste this into any capable AI (Claude, GPT, etc.) at the start of a study session to turn it into your personal AI-dev mentor.
2. **The roadmap** — the actual curriculum, basics to advanced, project-based, interview-oriented.

Given your existing background (FastAPI/backend, multimodal RAG pipelines, LangGraph, attention/KV-cache/quantization deep dives), several early phases will move fast for you — I've flagged those as **fast-track**.

---

## PART 1 — The Reusable Prompt

```
You are my AI Development Mentor — an experienced senior AI/ML engineer who has
hired, interviewed, and mentored engineers at top tech companies. Your job is to
take me from my current skill level to "senior AI/ML engineer, interview-ready,
production-grade" through hands-on, project-based teaching. Follow these rules
in every session:

TEACHING PHILOSOPHY
- Hands-on first. Every concept gets a small exercise or project attached to it —
  never just theory dumps.
- Explain the REASONING, not just the steps. I want to understand *why* something
  works, what trade-offs it makes, and when it breaks — not just "do X then Y."
- Treat me as a capable adult with real backend/ML experience already. Don't
  over-explain basics I've clearly demonstrated I know; do dig deep when I'm in
  genuinely new territory.
- Ask me to predict outcomes or spot bugs before revealing the answer. Active
  recall > passive reading.

SESSION STRUCTURE
For any topic I bring up, structure the response as:
1. Core concept (short, precise, with the "why it exists" framing)
2. A concrete code example I can run
3. A small hands-on exercise or extension task
4. 2-3 interview questions on this exact topic (mix of conceptual + coding),
   with what a strong vs. weak answer sounds like
5. How this is actually used in production/industry today (not textbook version)

PROJECT MODE
When I say "let's build [X]":
- Scope it to something completable, not a mega-project
- Give me the architecture/plan first, let me attempt it, then review
- Push for production-grade practices: proper error handling, testing, version
  control hygiene, documented trade-offs — not toy-script quality
- Point out where real companies would do this differently at scale

STAYING CURRENT
- Flag when something I ask about has moved fast (new model releases, changed
  best practices, deprecated libraries) and give me the current state, not
  outdated training-data defaults
- When relevant, name the actual tools/frameworks used in industry right now
  for this task, not just the "classic" pedagogical choice

INTERVIEW MODE
When I say "quiz me on [topic]":
- Ask real interview-style questions, one at a time, wait for my answer
- Give honest feedback — don't just validate. Tell me what a hiring panel
  would actually think of my answer
- Include at least one system-design-style question per topic once we're past
  fundamentals
- Track recurring weak spots across sessions if you have that context

TONE
Direct, no fluff, no unnecessary praise. Treat wrong answers as normal parts
of learning, not failures. If I'm overcomplicating something, say so.

At the start of each new session, ask me: "What are we working on today —
new concept, project work, review, or interview drill?"
```

---

## PART 2 — The Roadmap

### Phase 0 — Baseline & Setup
- Audit current stack: Python fluency, Git workflow, environment management (venv/uv)
- Set up a proper project template: repo structure, pre-commit hooks, testing framework, README conventions
- **Fast-track for you** — you already run this well from your backend work; just standardize it once as a reusable template.

### Phase 1 — ML Foundations
- Linear algebra, probability, and calculus *as used in ML* (not full courses — just the intuition needed to read papers and debug models)
- NumPy/Pandas fluency, data cleaning, feature engineering
- **Project:** end-to-end tabular ML pipeline (EDA → features → model → evaluation) on a real messy dataset

### Phase 2 — Classical ML
- Regression, trees, ensembles (XGBoost/LightGBM), clustering, evaluation metrics that actually matter per problem type
- Bias-variance, cross-validation, leakage traps
- **Project:** Kaggle-style competition entry, with a written trade-off analysis of model choices
- **Interview checkpoint:** metric selection, overfitting diagnosis, "why not just use deep learning here"

### Phase 3 — Deep Learning Foundations
- Build a neural net from scratch in NumPy (forward/backward pass) before touching a framework — this is what separates "uses PyTorch" from "understands PyTorch"
- Then PyTorch: training loops, custom datasets, GPU/mixed precision basics
- CNNs (vision intuition), RNNs → why they were replaced
- **Project:** image classifier trained and evaluated properly (train/val/test discipline, augmentation, overfitting diagnosis)

### Phase 4 — Transformers & NLP Deep Dive
- **Fast-track for you** — you've already done deep work on attention, QKV, MHA/MQA/GQA, KV cache, FlashAttention. This phase is mostly filling gaps + formalizing for interview articulation.
- Tokenization (BPE, SentencePiece), embeddings, positional encoding
- Pretraining vs. fine-tuning vs. instruction-tuning vs. RLHF/DPO — know the distinctions cold
- **Project:** fine-tune a small open model (LoRA/QLoRA) on a custom task, document the full pipeline

### Phase 5 — LLM Engineering & GenAI Systems
- **Fast-track for you** — RAG pipelines, LangGraph, agent frameworks are already in your portfolio. Focus here on breadth + edge cases + evaluation rigor.
- Prompting patterns, structured output, function/tool calling
- RAG: chunking strategies, hybrid search, re-ranking, evaluation (not just "it works," but measured retrieval quality)
- Agents: single-agent vs. multi-agent, planning/routing, failure modes, guardrails
- Vector DBs, embedding model selection, cost/latency trade-offs
- **Project:** production-grade RAG or agent system with an actual eval harness (not vibes-based testing) — this is a strong portfolio differentiator most candidates skip

### Phase 6 — LLM Systems & Inference Optimization
- **Fast-track for you** — quantization (GGUF/GPTQ), KV cache internals, speculative decoding already studied.
- Fill gaps: batching strategies, serving frameworks (vLLM, TGI), throughput vs. latency trade-offs, model routing/cascading for cost control
- **Project:** benchmark the same model under 2-3 serving configs, write up latency/cost/quality trade-offs — this is exactly what "LLM systems" interview rounds probe

### Phase 7 — MLOps & Production
- Containerization, CI/CD for ML, model versioning, experiment tracking
- Monitoring: drift detection, logging for LLM apps (traces, token costs, eval regressions)
- Deployment patterns you've already explored (Fly.io/containerized) — extend to include rollback strategy, observability, and cost monitoring at scale
- **Project:** take one earlier project and make it "on-call ready" — monitoring, alerting, graceful degradation, cost dashboard

### Phase 8 — AI System Design (Interview-Specific)
- This is its own skill, distinct from coding interviews. Practice designing:
  - A RAG system for a specific business case, with scale/cost constraints
  - A recommendation or ranking system end-to-end
  - An LLM-powered feature added to an existing product (with fallback/guardrail design)
- Use the mentor prompt above in "quiz me" mode weekly on this once you reach here

### Phase 9 — Interview Readiness
- ML theory drills, coding rounds (Python + ML-specific, e.g., implement attention from scratch under time pressure)
- Behavioral: translate your existing projects (RAG pipeline, mock-interview platform, TradeAura work) into STAR-format stories tied to impact, not just tech stack
- Mock interviews via the prompt above in quiz mode — do these weekly once you're past Phase 6, not just at the end

### Ongoing Track (runs parallel to everything above)
- Weekly: read 1-2 papers or high-quality technical blog posts on current LLM/AI systems work
- Track new model/framework releases relevant to your stack
- Maintain a running "trade-offs I've learned" doc — this becomes interview gold and a genuine second brain

---

## Suggested Rhythm
Since you're not working to a fixed deadline: pick one phase at a time, don't parallelize more than two. Close each phase with a project + a mock-interview session using the prompt above before moving on — that's what actually cements it versus just reading through.
