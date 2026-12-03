# AI Engineering Portfolio

Three hands-on projects covering the core skills of production AI systems.

| # | Project | Key skills | Status |
|---|---------|-----------|--------|
| 1 | [Employment Act RAG](01-rag/) | Section-aware chunking, embeddings, retrieval eval (Hit@k, MRR), hybrid search & LLM re-ranking experiments — 100% local | ✅ Done — Hit@5 100%, MRR 0.898 |
| 2 | [Multi-agent pipeline](02-multi-agent/) | LangGraph, planner → parallel workers → judge, code-based guardrails, failure handling | ✅ Done — 4 iterations documented, 3B limit analysed |
| 3 | [Browser agent](03-browser-agent/) | Playwright, text-based page observation, agent loop with code guardrails, task-suite eval | 🚧 In progress |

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
