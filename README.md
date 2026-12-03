<p align="center">
  <img src="assets/banner.svg" alt="AI Engineering Portfolio — RAG, multi-agent and browser agent, fully local and measured" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/LLM-Ollama%20%C2%B7%20local-000000?logo=ollama&logoColor=white" alt="Ollama local">
  <img src="https://img.shields.io/badge/agents-LangGraph-1C3C3C?logo=langchain&logoColor=white" alt="LangGraph">
  <img src="https://img.shields.io/badge/browser-Playwright-2EAD33?logo=playwright&logoColor=white" alt="Playwright">
  <img src="https://img.shields.io/badge/API%20keys-none-3ee0b0" alt="No API keys">
</p>

<p align="center">
  <b>Three AI engineering projects — retrieval, multi-agent orchestration and autonomous browsing —<br>
  built on a laptop with a 3B local model, and evaluated with real numbers instead of demos.</b>
</p>

<p align="center">
  <a href="#-projects">Projects</a> ·
  <a href="#-key-findings">Key findings</a> ·
  <a href="#-how-they-fit-together">Architecture</a> ·
  <a href="#-quickstart">Quickstart</a> ·
  <a href="#-repository-layout">Layout</a>
</p>

---

## 📦 Projects

<table>
  <tr>
    <th width="33%">01 · RAG system</th>
    <th width="33%">02 · Multi-agent pipeline</th>
    <th width="33%">03 · Browser agent</th>
  </tr>
  <tr valign="top">
    <td>
      Ask plain-English questions about <b>Malaysia's Employment Act 1955</b>; get answers grounded in the law with section citations.
      <br><br>
      <b>100%</b> Hit@5 · <b>0.898</b> MRR<br>
      on a 35-question labelled test set
      <br><br>
      <a href="01-rag/">Read more →</a>
    </td>
    <td>
      A <b>LangGraph</b> planner splits multi-issue questions, parallel workers research each part with Project 1's RAG, and a judge verifies the reply.
      <br><br>
      <b>4</b> code-based checks<br>
      <b>4</b> documented iterations
      <br><br>
      <a href="02-multi-agent/">Read more →</a>
    </td>
    <td>
      Give it a goal; it drives a real browser (<b>Playwright + Edge</b>) step by step, seeing each page as text the model can act on.
      <br><br>
      <b>8</b>-task benchmark<br>
      done-gate · domain lock · loop detection
      <br><br>
      <a href="03-browser-agent/">Read more →</a>
    </td>
  </tr>
</table>

### Example

```text
> how many days of paternity leave?

A married male employee shall be entitled to a paid paternity leave at his ordinary
rate of pay for a period of seven consecutive days in respect of each confinement.
[Section 60FA(1)]
```
The same model **without retrieval** answered *"2 days"* — confidently wrong. That gap is what Project 1 is about.

---

## 🔍 Key findings

| | Finding | Evidence |
|---|---|---|
| 📏 | **Evaluate before optimising.** Hybrid search and LLM re-ranking *lowered* retrieval quality on this data, so the simpler pipeline shipped. | MRR 0.898 (dense) vs 0.824 (hybrid) vs 0.798 (re-rank) — [Project 1](01-rag/#results) |
| 🧱 | **Put checks in code, not in the LLM.** An LLM judge rejected correct drafts and passed wrong ones; deterministic citation, number and grounding checks didn't. | 4-iteration dev log — [Project 2](02-multi-agent/#development-log--what-broke-and-how-it-was-fixed) |
| 🛡️ | **Scope limits belong in code.** Without a domain lock, the browser agent hit a 403 and reasoned *"try to bypass the security verification."* | Run-by-run traces — [Project 3](03-browser-agent/#what-the-numbers-say) |
| 🧠 | **Know where the model is the limit.** Both agent projects reach a point where the right evidence or link is in front of the 3B model and it still picks wrong. | Thought/action mismatch, ignored feedback — [Projects 2](02-multi-agent/#honest-limitation) & [3](03-browser-agent/#what-the-numbers-say) |

---

## 🧩 How they fit together

```mermaid
flowchart LR
    subgraph P1["01 · RAG"]
        PDF[(Employment Act<br/>PDF)] --> CH[section-aware<br/>chunker] --> IDX[(embeddings<br/>index)]
        Q1([question]) --> RET[retrieve top-5] --> GEN[cited answer]
        IDX --> RET
    end

    subgraph P2["02 · Multi-agent (LangGraph)"]
        PL[planner] --> W1[worker] & W2[worker] & W3[worker]
        W1 & W2 & W3 --> SY[synthesizer] --> JU{judge}
        JU -- fail --> SY
    end

    subgraph P3["03 · Browser agent"]
        OB[observe page<br/>as text] --> TH[think:<br/>JSON action] --> AC[act] --> OB
    end

    GEN -. reused as tool .-> W1
    LLM[["llm.py<br/>Ollama · llama3.2:3b<br/>nomic-embed-text"]]
    LLM -.-> P1 & P2 & P3
```

All three share one tiny wrapper, [`llm.py`](llm.py): `ask()` and `embed()` over a local Ollama server.
Switching every project to a bigger model is a one-line change in `.env`.

---

## 🛠️ Tech stack

| Layer | Tools |
|---|---|
| Models | [Ollama](https://ollama.com) · `llama3.2:3b` (chat, JSON mode) · `nomic-embed-text` (embeddings) |
| Retrieval | NumPy cosine search · BM25 from scratch · reciprocal rank fusion · pypdf |
| Orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) — `Send` fan-out, reducers, conditional retry edges |
| Browser | [Playwright](https://playwright.dev/python/) driving the installed Microsoft Edge |
| Evaluation | Hit@k, MRR, labelled question sets, code-checked task suites, JSONL run logs |

---

## 🚀 Quickstart

**Prerequisites:** Python 3.11+, [Ollama](https://ollama.com/download), and Microsoft Edge or Chrome (for Project 3).

```bash
git clone https://github.com/BryonSavero23/ai-resume-projects.git
cd ai-resume-projects

ollama pull llama3.2:3b
ollama pull nomic-embed-text

python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1      macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env

python hello.py             # sanity check: chat + embeddings
```

Then try each project:

```bash
python 01-rag/ingest.py                                   # build the index (~3 min on CPU)
python 01-rag/answer.py "how many days of annual leave?"

python 02-multi-agent/run.py "I'm pregnant, my boss wants me to work on my rest day and hasn't paid my overtime. What are my rights?"

python 03-browser-agent/eval_agent.py --show books-price
```

> On a CPU-only laptop, expect ~15–60 s per LLM call. Every project reads `CHAT_MODEL` from `.env`, so a stronger machine can try `llama3.1:8b` with no code changes.

---

## 📁 Repository layout

```text
ai-resume-projects/
├── llm.py, config.py        shared Ollama wrapper + model settings
├── 01-rag/
│   ├── chunking.py          PDF → section-aware chunks
│   ├── ingest.py            chunks → embeddings index
│   ├── search.py            NumPy cosine search
│   ├── answer.py            retrieval-augmented, cited answers
│   ├── rerank.py            BM25, hybrid RRF, LLM re-ranker experiments
│   └── eval/                labelled questions, Hit@k / MRR, run history
├── 02-multi-agent/
│   ├── agents.py            planner, worker, synthesizer, judge + code checks
│   ├── graph.py             LangGraph wiring
│   └── run.py               streams each agent's progress
├── 03-browser-agent/
│   ├── browser.py           page → text observation, element ranking, actions
│   ├── agent.py             observe → think → act loop + guardrails
│   ├── eval_agent.py        8-task benchmark, success checked in code
│   └── tasks.jsonl
└── assets/banner.svg
```

---

## 🗺️ Next steps

- [ ] Re-run Projects 2 & 3 with an 8B model to quantify the model-capacity limit
- [ ] Answer-level evaluation for Project 1 (faithfulness, citation accuracy, refusals)
- [ ] Repeat each browser task 3× and report mean ± spread
- [ ] Add the Sabah & Sarawak Labour Ordinances

---

<p align="center">
  Built by <a href="https://github.com/BryonSavero23"><b>Bryon Savero</b></a><br>
  <sub>Answers about the Employment Act are general information, not legal advice.</sub>
</p>
