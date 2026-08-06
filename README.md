# 🎓 Self-Evaluating Lesson Content Generator

An agentic system that **generates** a beginner lesson on a given topic, **evaluates** it against a strict binary rubric, and **regenerates** on failure — deciding on its own whether the content is good enough to ship, with memory that persists across sessions.

> Example topic: **Introduction to RAG (Retrieval-Augmented Generation)**

---

## Table of Contents

- [Why this architecture](#-why-this-architecture)
- [How the loop works](#-how-the-loop-works)
- [The rubric](#-the-rubric)
- [Memory: two tiers](#-memory-two-tiers)
- [Project structure](#-project-structure)
- [Setup & run](#-setup--run)
- [Design decisions & trade-offs](#-design-decisions--trade-offs)
- [Known limitations](#-known-limitations)
- [What a demo run shows](#-what-a-demo-run-shows)

---

## 🧠 Why this architecture

The goal here isn't "write a good prompt" — it's "own the loop that judges its own output." Three things follow from that:

1. **Generation and evaluation must be separate concerns.** A model can't be trusted to grade its own homework — so a *different* model does the grading.
2. **The rubric must be binary, not scored.** No partial credit means no ambiguity about whether a retry is warranted.
3. **The loop must provably terminate.** Every retry path is bounded, and there's always a defined exit — pass, or max retries reached.

The system is built as a small **LangGraph** state machine with two nodes and one conditional router, wrapped in a **Streamlit** UI for observability.

```mermaid
flowchart TD
    A([Start: topic]) --> B[generate_lesson]
    B --> C[evaluate_lesson]
    C --> D{should_regenerate}
    D -- "all 6 checks pass" --> E([END: ship it ✅])
    D -- "fail, retries < 2" --> B
    D -- "fail, retries == 2" --> F([END: best effort ⚠️])
    C -.-> G[(eval_memory.json<br/>cross-run memory)]
    G -.-> B
```

---

## 🔁 How the loop works

| Stage | Component | What happens |
|---|---|---|
| **Generate** | `generate_lesson` (qwen, temp 0.3) | Writes a standalone beginner lesson for the target learner. Injects cross-run memory + the most recent failure reason (if retrying). |
| **Evaluate** | `evaluate_lesson` (deepseek-r1, temp 0.1, structured output) | Grades the draft against 6 hard pass/fail checks. No partial credit — a single unexplained jargon word is an automatic fail on that dimension. |
| **Route** | `should_regenerate` (pure function) | Reads `passed_all` from state. Returns `pass`, `retry`, or `max_retries_reached`. **No side effects** — all state mutation happens inside `evaluate_lesson`, keeping the router safe for LangGraph's execution model. |
| **Retry** | back to `generate_lesson` | The exact `failure_reason` from the evaluator is fed back into the next generation prompt as an urgent fix instruction. |

**Termination guarantee:** retries are capped at 2 (`retries >= 2 → max_retries_reached`), so the graph always reaches `END` regardless of how the evaluator judges the content.

---

## ✅ The rubric

Six independent, binary checkpoints — every one must pass, no averaging:

| Check | Question it answers |
|---|---|
| `is_accurate` | Is the content factually accurate and internally consistent? |
| `is_beginner_friendly` | Is the language suitable for a 12th-grade graduate with limited English? |
| `has_examples` | Does it teach using at least one concrete example? |
| `covers_key_points` | Does it cover *what it is*, *why it matters*, and *how it works*? |
| `no_unexplained_jargon` | Is the text completely free of unexplained technical jargon? |
| `coherent_flow` | Does the lesson have a logical, easy-to-follow teaching flow? |

Enforced via a Pydantic schema (`EvaluationRubric`) passed to the evaluator model through `with_structured_output`, so the grading output is a typed object, not free text to parse.

On any failure, the evaluator also returns a `failure_reason` — a specific, actionable explanation of what broke and why, which is what gets fed back on retry.

---

## 💾 Memory: two tiers

The system doesn't just retry blindly — it remembers failure patterns at two different scopes:

| Tier | Scope | Storage | Purpose |
|---|---|---|---|
| **Short-term** | Within a single run | `rejection_log` (in-memory state) | Feeds the *most recent* failure directly back into the next retry's prompt as an urgent correction. |
| **Long-term** | Across runs & sessions | `eval_memory.json` (disk) | Every failure reason from every run (deduplicated) is appended here and injected into *every future* generation prompt — including for brand-new topics — so the system doesn't repeat the same mistake twice. |

This is what makes the system **self-evolving** rather than just self-correcting: a jargon mistake caught today makes tomorrow's first draft — on a different topic — less likely to make the same mistake.

---

## 📁 Project structure

```
.
├── agent.py            # LangGraph state machine: nodes, rubric, memory, routing
├── app.py               # Streamlit UI: run the agent, inspect results, download lesson
├── eval_memory.json      # Cross-run memory (generated at runtime, committed here as demo evidence)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Setup & run

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) running locally
- Pulled models:
  ```bash
  ollama pull qwen3.5:9b
  ollama pull deepseek-r1:8b
  ```

### Install

```bash
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run the UI

```bash
streamlit run app.py
```

Enter a topic (defaults to *"Introduction to RAG (Retrieval-Augmented Generation)"*), click **Generate Lesson**, and watch the sidebar for cross-run memory and the main panel for the rubric checks + rejection log.

### Run headless (CLI)

```bash
python agent.py
```

Prints the final draft, evaluation results, and rejection history to stdout.

---

## 🎯 Design decisions & trade-offs

**Why two separate local models instead of one?**
Using the same model to write and grade its own work risks it rubber-stamping its own blind spots. `qwen3.5:9b` generates; `deepseek-r1:8b` — a reasoning-tuned model — grades independently at low temperature (0.1) for consistent, strict judgments. The trade-off is latency (two model loads per cycle instead of one), which is acceptable for a content pipeline that isn't real-time.

**Why binary rubric over a scored rubric?**
A 1–10 scale invites the generator to optimize for "good enough" rather than "correct." Binary, no-partial-credit checks force every dimension to be unambiguously resolved before shipping.

**Why is the router a pure function?**
`should_regenerate` only reads `state["eval_results"]["passed_all"]` and `state["retry_count"]` — it never mutates state. All bookkeeping (appending to `rejection_log`, incrementing `retry_count`, writing to `eval_memory.json`) happens inside `evaluate_lesson`, a proper graph node. Conditional-edge functions in LangGraph are meant to route, not mutate; keeping side effects out of the router avoids relying on undefined/implementation-specific behavior and keeps the graph safe if checkpointing or parallel execution is added later.

**Why save memory on every failure, not just terminal failures?**
A topic that fails once and is corrected on retry 1 still represents a real mistake worth remembering — restricting memory writes to only the topics that exhausted all retries would silently throw away most of the learning signal.

**Why `"is_accurate"` says "internally consistent" rather than "grounded"?**
There's no retrieval or external fact-checking step here — the evaluator judges accuracy from its own knowledge and the draft's internal coherence. "Grounded" would overstate what's actually being verified.

---

## ⚠️ Known limitations

- **No external grounding/retrieval for fact-checking** — accuracy is judged by an LLM's internal knowledge, not verified against a source of truth.
- **Local models only** — quality is bounded by what `qwen3.5:9b` / `deepseek-r1:8b` can produce at these sizes; a larger or hosted model would likely need fewer retries.
- **Retry cap is fixed at 2** — a topic that's genuinely hard to explain simply may hit `max_retries_reached` and ship an imperfect draft; this is a deliberate trade-off for guaranteed termination, not a bug.
- **Memory is a flat failure-reason list**, not clustered/summarized — at scale this would benefit from periodic consolidation (e.g. "3 separate jargon failures around vector embeddings" → one general instruction).

---

## 🎬 What a demo run shows

1. **Cold generation** on "Introduction to RAG" — first-pass draft.
2. **Evaluator catching a real or deliberately injected failure** (e.g. unexplained jargon, missing example) — rubric fails, `failure_reason` is specific and actionable.
3. **Regeneration** using that exact reason — draft improves on the flagged dimension.
4. **Pass**, loop terminates, lesson + rejection log are surfaced in the UI.
5. **Sidebar memory** shows failure patterns learned from *previous, separate* runs — proof the long-term memory tier persists across sessions, not just within one.
