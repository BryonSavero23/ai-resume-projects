<p align="center"><a href="../">🏠 Portfolio</a> · <b>01 · RAG</b> · <a href="../02-multi-agent/">02 · Multi-agent</a> · <a href="../03-browser-agent/">03 · Browser agent</a></p>

# Employment Act RAG — local, cited, evaluated

Ask plain-English questions about **Malaysia's Employment Act 1955** (as amended to 1 Jan 2023)
and get answers grounded in the law, with section citations. Runs **100% locally** with Ollama —
no API keys, no data leaves the machine.

```
> how many days of paternity leave?

A married male employee shall be entitled to a paid paternity leave at his ordinary
rate of pay for a period of seven consecutive days in respect of each confinement.
[Section 60FA(1)]

Retrieved: §60FA (0.81), §60E (0.68), §60F (0.68), §42 (0.67), §60E (0.67)
```

The same model **without** retrieval answered *"a minimum of 2 days"* — confidently wrong.
That gap is the whole point of RAG.

## How it works

```
PDF ──► section-aware chunker ──► nomic-embed-text ──► vectors.npy
                                                           │
question ──► embed ("search_query:") ──► cosine top-5 ─────┘
                                              │
                         numbered sources + strict prompt ──► llama3.2:3b ──► cited answer
```

| Step | File | Key decision |
|---|---|---|
| Chunking | `chunking.py` | Split by **legal section**, not fixed size; long sections split with overlap; every chunk prefixed with PART + section title. Repealed sections, TOC and page headers removed. → 126 sections, 166 chunks. |
| Indexing | `ingest.py` | `nomic-embed-text` with its `search_document:` / `search_query:` task prefixes; vectors L2-normalised so dot product = cosine. |
| Retrieval | `search.py` | Brute-force numpy matrix multiply — <1 ms at this scale; no vector DB needed. |
| Generation | `answer.py` | Answer only from sources, cite `[Section X]`, fixed refusal string when not covered; `temperature=0`; `num_ctx` raised so sources aren't silently truncated. |
| Evaluation | `eval/` | 35 labelled questions (22 formal, 13 casual) + 5 out-of-scope. Hit@k and MRR. |
| Re-ranking | `rerank.py` | BM25 (from scratch), hybrid RRF fusion, LLM listwise re-ranker — all evaluated. |

## Results

Retrieval quality on 35 labelled questions:

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR | Time (35 q) |
|---|---|---|---|---|---|
| **Dense embeddings (default)** | **82.9%** | **97.1%** | **100%** | **0.898** | 3 s |
| Hybrid: dense + BM25 (RRF) | 71.4% | 97.1% | 97.1% | 0.824 | 5 s |
| Dense top-10 + LLM re-rank | 62.9% | 97.1% | 100% | 0.798 | 34 min |
| Hybrid + LLM re-rank | 51.4% | 88.6% | 97.1% | 0.717 | 25 min |
| BM25 only | 54.3% | 77.1% | 85.7% | 0.661 | <1 s |

Dense Hit@1 by phrasing: **formal 95.5%**, **casual 61.5%**.

### Findings

1. **Hit@5 = 100%** — the correct section always reaches the LLM, so answer errors aren't caused by retrieval.
2. **Casual phrasing is the weak spot** ("sack me" vs *"terminate her services"*, "off day" vs *"rest day"*). All misses were at rank 2–4.
3. **BM25 hurts here.** Users say *salary*; the Act says *wages* — classic vocabulary mismatch. Equal-weight RRF let BM25's bad rankings drag dense results down.
4. **A 3B LLM is a poor re-ranker.** It improved casual queries (61.5% → 69.2% Hit@1) but broke formal ones (95.5% → 59.1%), mostly by promoting *adjacent* sections (§13 over §12, §20 over §19), at ~58 s/query on CPU.
5. **Decision:** ship dense-only retrieval. Re-ranking is worth revisiting with a dedicated cross-encoder or a larger model — not by tuning weights on a 35-question set (that would overfit the eval).

### Answer behaviour (spot checks)

| Question | Result |
|---|---|
| Paternity leave days | ✅ 7 consecutive days [§60FA] (no-RAG: "2 days" ✗) |
| Can I be fired for being pregnant? | ✅ Used §41A (retrieved at rank 2): 3 exceptions + employer's burden of proof |
| Return early from maternity leave | ✅ §37(1)(aa): employer consent + medical certificate |
| Exam leave (not in the Act) | ✅ "The Employment Act 1955 does not cover this." |

## Limitations

- 35 questions written by the author with knowledge of the Act — small and possibly biased. One question ≈ 2.9 points of Hit@1.
- Covers the Act only; regulations and orders (e.g. minimum wage, overtime caps) are out of scope.
- Peninsular Malaysia & Labuan only (Sabah/Sarawak have separate ordinances). Not legal advice.

## Run it

From the repo root (see main README for setup):

```powershell
python 01-rag/ingest.py                                   # build the index (~3 min on CPU)
python 01-rag/answer.py "how many days of annual leave?"  # ask a question
python 01-rag/answer.py --no-rag "..."                    # same model, no retrieval
python 01-rag/search.py                                   # inspect raw retrieval
python 01-rag/eval/eval_retrieval.py dense hybrid bm25    # reproduce the table
```

## Next steps

- Answer-level evaluation (faithfulness, citation accuracy, refusal on the 5 out-of-scope questions)
- Cross-encoder re-ranker; query rewriting for casual phrasing
- Add the Sabah & Sarawak Labour Ordinances and key regulations
