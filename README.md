# AI Engineering Portfolio

Three hands-on projects covering the core skills of production AI systems.

| # | Project | Key skills | Status |
|---|---------|-----------|--------|
| 1 | [Employment Act RAG](01-rag/) | Section-aware chunking, embeddings, retrieval eval (Hit@k, MRR), hybrid search & LLM re-ranking experiments — 100% local | ✅ Done — Hit@5 100%, MRR 0.898 |
| 2 | [Multi-agent pipeline](02-multi-agent/) | LangGraph, planner → parallel workers → judge, code-based guardrails, failure handling | ✅ Done — 4 iterations documented, 3B limit analysed |
| 3 | [Browser agent](03-browser-agent/) | Playwright, text-based page observation, agent loop with code guardrails (done-gate, domain lock), task-suite eval | ✅ Done — 2 runs analysed, 3B limit documented |

## What the three projects show together

All three run on a laptop with a 3B local model, and all three are **measured**, not demoed:

- **Evaluate before optimising.** Project 1's eval showed hybrid search and LLM re-ranking *lowered* MRR (0.898 → 0.72–0.82), so the simpler pipeline shipped.
- **Put checks in code, not in the LLM.** Project 2's judge and Project 3's done-gate / domain lock are deterministic: citation, number, grounding and scope checks a small model can't talk its way past.
- **Know where the model is the limit.** Both agent projects reach the point where the right evidence or the right link is in front of the model and it still picks wrong — documented with traces, plus the one-line change (a larger model) to test it.

## Setup (Windows / PowerShell)

Everything runs locally with [Ollama](https://ollama.com) — no API keys or costs.

```powershell
ollama pull llama3.2:3b
ollama pull nomic-embed-text

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python hello.py
```
