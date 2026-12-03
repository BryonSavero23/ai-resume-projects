"""Step 5 — measure retrieval quality instead of eyeballing it.

    python 01-rag/eval/eval_retrieval.py              # score the current retriever
    python 01-rag/eval/eval_retrieval.py --show-misses
    python 01-rag/eval/eval_retrieval.py dense bm25 hybrid            # fast (no LLM)
    python 01-rag/eval/eval_retrieval.py rerank hybrid+rerank         # slow: 1 LLM call/question

For every answerable question in questions.jsonl we know which section(s)
contain the answer. We search, then record the RANK of the first correct chunk.

Metrics (standard in IR / RAG papers):
  Hit@k  — % of questions whose correct section appears in the top k.
           Hit@5 matters most: the LLM sees the top 5, so a miss here means
           the answer is impossible no matter how good the model is.
  MRR    — Mean Reciprocal Rank: average of 1/rank (1st=1.0, 2nd=0.5, 3rd=0.33,
           not found=0). One number that rewards ranking the answer HIGH.

Results are appended to results.jsonl so you can compare runs (step 6).
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from config import EMBED_MODEL   # noqa: E402
from search import Index         # noqa: E402

K = 10   # retrieve 10 so we can see *how far* a miss was


def first_correct_rank(hits, gold: list[str]) -> int | None:
    for rank, h in enumerate(hits, 1):
        if h.chunk["section"] in gold:
            return rank
    return None


def evaluate(search_fn, label: str, show_misses: bool = False) -> dict:
    rows = [json.loads(l) for l in (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["sections"]]           # retrieval eval: answerable only

    t0, ranks, per_q = time.time(), [], []
    for r in rows:
        hits = search_fn(r["question"], K)
        rank = first_correct_rank(hits, r["sections"])
        ranks.append(rank)
        per_q.append({**r, "rank": rank, "top3": [h.chunk["section"] for h in hits[:3]]})
    secs = time.time() - t0

    n = len(ranks)
    hit = lambda k: sum(1 for x in ranks if x and x <= k) / n
    mrr = sum(1 / x for x in ranks if x) / n
    by_style = {}
    for q in per_q:
        by_style.setdefault(q["style"], []).append(q["rank"])

    print(f"\n=== {label} — {n} questions, {secs:.1f}s ===")
    print(f"Hit@1 {hit(1):6.1%}   Hit@3 {hit(3):6.1%}   Hit@5 {hit(5):6.1%}   Hit@10 {hit(10):6.1%}   MRR {mrr:.3f}")
    for style, rs in by_style.items():
        print(f"  {style:7s} Hit@1 {sum(1 for x in rs if x == 1) / len(rs):6.1%}   "
              f"Hit@5 {sum(1 for x in rs if x and x <= 5) / len(rs):6.1%}   (n={len(rs)})")

    misses = [q for q in per_q if q["rank"] != 1]
    if show_misses or len(misses) <= 12:
        print(f"\nNot ranked #1 ({len(misses)}):")
        for q in sorted(misses, key=lambda q: q["rank"] or 99):
            where = f"rank {q['rank']}" if q["rank"] else "NOT in top 10"
            print(f"  {where:14s} want §{'/'.join(q['sections']):12s} got {q['top3']}  ← {q['question']}")

    result = {"time": datetime.now().isoformat(timespec="seconds"), "label": label,
              "embed_model": EMBED_MODEL, "n": n, "hit@1": hit(1), "hit@3": hit(3),
              "hit@5": hit(5), "hit@10": hit(10), "mrr": mrr, "per_question": per_q}
    with open(HERE / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
    return result


if __name__ == "__main__":
    from rerank import RerankIndex
    ix = RerankIndex()
    configs = {
        "dense":        (ix.search,               "baseline: dense embeddings"),
        "bm25":         (ix.search_bm25,          "BM25 keywords only"),
        "hybrid":       (ix.search_hybrid,        "hybrid: dense + BM25 (RRF)"),
        "rerank":       (ix.search_dense_rerank,  "dense top-10 + LLM re-rank"),
        "hybrid+rerank":(ix.search_hybrid_rerank, "hybrid top-10 + LLM re-rank"),
    }
    chosen = [a for a in sys.argv[1:] if a in configs] or ["dense"]
    summary = []
    for name in chosen:
        fn, label = configs[name]
        r = evaluate(fn, label, "--show-misses" in sys.argv)
        summary.append((label, r))
    if len(summary) > 1:
        print("\n=== Summary ===")
        print(f"{'retriever':32s} Hit@1   Hit@3   Hit@5   MRR")
        for label, r in summary:
            print(f"{label:32s} {r['hit@1']:5.1%}  {r['hit@3']:5.1%}  {r['hit@5']:5.1%}  {r['mrr']:.3f}")
