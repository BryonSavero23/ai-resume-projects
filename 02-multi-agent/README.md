<p align="center"><a href="../">🏠 Portfolio</a> · <a href="../01-rag/">01 · RAG</a> · <b>02 · Multi-agent</b> · <a href="../03-browser-agent/">03 · Browser agent</a></p>

# Multi-agent Employment Act assistant (LangGraph)

Employees rarely ask one clean question. They write *"I'm pregnant, my boss wants me to work on my
rest day and hasn't paid my overtime. What are my rights?"* — three legal topics in one message.

This project wraps [Project 1's RAG system](../01-rag/) in a **LangGraph** multi-agent pipeline that
splits the message, researches each part in parallel, writes one cited reply, and checks it before
returning. Fully local (Ollama, `llama3.2:3b`).

```mermaid
flowchart TD
    Q(["question"]) --> PL["planner"]
    PL -.->|"Send x N"| W["worker (RAG)"]
    W --> SY["synthesizer"]
    SY --> JU{"judge"}
    JU -.->|"pass, or out of retries"| A(["answer"])
    JU -.->|"fail + feedback"| SY
```

| Agent | LLM calls | Job | Failure handling |
|---|---|---|---|
| **Planner** | 1 | Split the message into ≤4 issues, each with a `quote` from the user's text | Ungrounded issues dropped in code; if none survive → split the message into its own clauses |
| **Worker** ×N | 1 each | Project 1's RAG (retrieve top-5 + cited answer), run in parallel via `Send` | Exceptions recorded as a failed finding; the pipeline continues |
| **Synthesizer** | 1 | Merge findings into one reply, keeping citations | If every worker failed → fixed "couldn't look this up" reply, no LLM call |
| **Judge** | 1 | 4 code checks + 1 narrow LLM check (below) | Max 1 retry, then returns best draft **with a visible warning** |

~5–7 LLM calls per question; 1.5–3.5 min on a CPU laptop.

## The judge: code where possible, LLM only where necessary

| Check | How | Catches |
|---|---|---|
| Invented sections | **code** — cited sections ⊆ retrieved sections | `[Section 999]` |
| Missing citations | **code** | uncited answers |
| Invented numbers | **code** — every number in the reply must appear in the notes (`"ninety-eight"` → 98, `"one and half"` → 1.5) | `"24 months → 16 days"` arithmetic |
| Wrong-section citations | **code** — each sentence's numbers must appear in the text of *the section cited in that sentence* | `1.5× overtime [Section 60]` (it's §60A) |
| Ignored sub-question | LLM, given a checklist | parts of the message left unanswered |

## Development log — what broke and how it was fixed

Each version was run on the same two questions: a simple one (*"how many days of annual leave?"*)
and the 3-topic one above.

| Version | Change | What happened | Lesson |
|---|---|---|---|
| **v1** | Open-ended planner + "is this accurate?" judge | Planner turned a 1-topic question into **4** sub-questions (3 invented). Judge **rejected all 6 drafts**, including correct ones. 3-topic reply said rest-day pay *"isn't covered"* — §60 covers it. 5–8 min/question. | Small models need narrow, checkable tasks, not "review this". |
| **v2** | Few-shot planner examples; checklist judge | Simple question fixed (1 sub-question, 90 s). But the planner **copied the few-shot examples verbatim** (wages, termination, sick leave, paternity) — a pregnant employee was told about *paternity* leave — **and the judge passed it**, because it checked the reply against the (wrong) plan. Synthesizer also did its own arithmetic: *"24 months → 16 days"* (wrong; it's 12). | **Example leakage.** And a verifier anchored to another agent's output inherits its errors. |
| **v3** | Planner must quote the user; code drops ungrounded issues; code number check | Simple question **fully correct**: all three tiers (8/12/16 days), each cited; a citation-less first draft was caught and fixed. 3-topic: grounding too strict (`"I am pregnant"` ≠ `"I'm pregnant"`) → no plan; reply cited **1.5× overtime to §60** (it's §60A). | Move checks into code — but make them robust to paraphrase. |
| **v4** | Fuzzy grounding (contractions, ≥60% word overlap); clause-split fallback; per-sentence citation check | Fallback produced the right 3 sub-questions and retrieval found **§41A, §60, §60A**. But the reply still **omitted** dismissal protection (§41A) and the 1.5× rate, misread §60A as a complaints procedure, and cited little. The judge passed: every check verifies claims that are *present*, none detects what's *missing*. | See limitation below. |

## Honest limitation

By v4 the **pipeline delivers the right evidence** — the correct sections reach the synthesizer —
but **`llama3.2:3b` cannot reliably turn three sections of legal text into one complete, correctly
cited answer**. More prompt rules gave diminishing returns. This is a model-capacity limit, not an
orchestration bug: single-topic questions (one worker, one section) are answered correctly.

What would close the gap:
1. **A larger model** for the synthesizer (e.g. `llama3.1:8b`) — a one-line `.env` change, not run here due to laptop limits.
2. **A coverage check in code**: each sub-question's top retrieved section must be cited in the reply. Would have flagged the missing §41A.
3. **Per-sub-question answers**: present each worker's (already correct, cited) answer under its own heading instead of asking the model to merge them — less fluent, far more reliable with small models.

## Run it

From the repo root (see main README for setup):

```powershell
python 02-multi-agent/run.py "I'm pregnant, my boss wants me to work on my rest day and hasn't paid my overtime. What are my rights?"
python 02-multi-agent/run.py --graph          # print the graph as Mermaid
```

`run.py` streams each agent's progress with timings, e.g.:

```
[planner  10.6s] plan failed (...) -> fallback: split into 3 clauses: ... "I'm pregnant" | ... "work on my rest day" | ... "hasn't paid my overtime"
[worker   47.0s] ok: Employment Act rules relevant to: "I'm pregnant"
[worker   90.9s] ok: ... "my boss wants me to work on my rest day"
[worker  138.9s] ok: ... "hasn't paid my overtime"
[synthesizer 29.2s] draft #1 (165 words)
[judge    12.8s] PASS
```

| File | Contents |
|---|---|
| `agents.py` | The four agents + grounding, number and citation checks |
| `graph.py` | LangGraph wiring: `Send` fan-out, `operator.add` reducer, conditional retry edge |
| `run.py` | CLI that streams node updates |
