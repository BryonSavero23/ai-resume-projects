"""Step 6 — improve the ranking. Two techniques, both evaluated in eval_retrieval.py.

A) HYBRID SEARCH  (BM25 keywords + dense embeddings, merged with Reciprocal Rank Fusion)
   Embeddings capture *meaning*; BM25 captures *exact words* ("overtime", "60FA").
   They fail differently, so combining them is a cheap, standard win.

B) LLM RE-RANKER
   Retrieve top 10 cheaply, then ask the chat model which candidates actually answer
   the question. Slower (1 LLM call per question) but it *understands* that
   "sack me" == "terminate her services".
"""
import math
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from llm import ask             # noqa: E402
from search import Hit, Index   # noqa: E402

# ---------------------------------------------------------------- A) BM25, from scratch
_STOP = set("""a an the of to in on for and or is are be by with any his her he she it its
this that such as at from shall may i my me can do does how what when who whom which
much many if not no under""".split())


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP and len(w) > 1]


class BM25:
    """Okapi BM25: a word scores higher if it's RARE across chunks (idf) and FREQUENT
    in this chunk (tf) — with diminishing returns (k1) and length normalisation (b)."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = sum(self.lens) / len(self.lens)
        df = Counter(w for tf in self.tfs for w in tf)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, length in zip(self.tfs, self.lens):
            s = 0.0
            for w in q:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg))
            out.append(s)
        return out


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: score(doc) = sum over rankers of 1/(k + rank).
    Uses only ranks, so we never have to compare BM25 scores with cosine scores."""
    fused = Counter()
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            fused[doc] += 1 / (k + rank)
    return [doc for doc, _ in fused.most_common()]


class HybridIndex(Index):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.bm25 = BM25([c["text"] for c in self.chunks])

    def search_bm25(self, question: str, k: int = 5) -> list[Hit]:
        s = self.bm25.scores(question)
        top = sorted(range(len(s)), key=lambda i: -s[i])[:k]
        return [Hit(s[i], self.chunks[i]) for i in top]

    def search_hybrid(self, question: str, k: int = 5, depth: int = 30) -> list[Hit]:
        dense = self.vectors @ self.embed_query(question)
        dense_rank = sorted(range(len(dense)), key=lambda i: -dense[i])[:depth]
        s = self.bm25.scores(question)
        bm25_rank = sorted(range(len(s)), key=lambda i: -s[i])[:depth]
        fused = rrf([dense_rank, bm25_rank])[:k]
        return [Hit(float(dense[i]), self.chunks[i]) for i in fused]


# ---------------------------------------------------------------- B) LLM re-ranker
RERANK_PROMPT = """Question from an employee: "{question}"

Below are numbered passages from Malaysia's Employment Act 1955.
Which passages DIRECTLY answer the question? Think about what the employee means
(e.g. "sack" = terminate, "off day" = rest day, "labour department" = Director General).

{passages}

Reply with ONLY the numbers of the 3 most relevant passages, best first, comma-separated.
Example reply: 4, 1, 7"""


def llm_rerank(question: str, hits: list[Hit], k: int = 5) -> list[Hit]:
    passages = []
    for i, h in enumerate(hits, 1):
        c = h.chunk
        body = " ".join(c["text"].split("\n", 2)[-1].split()[:60])   # first ~60 words is enough
        passages.append(f"[{i}] Section {c['section']} — {c['title']}: {body}...")
    reply = ask(RERANK_PROMPT.format(question=question, passages="\n".join(passages)))

    picked = []
    for n in re.findall(r"\d+", reply):
        i = int(n) - 1
        if 0 <= i < len(hits) and i not in picked:
            picked.append(i)
    # LLM's picks first, then everything else in the original order (so a bad
    # or empty reply can never make results WORSE than "no re-ranking")
    order = picked[:3] + [i for i in range(len(hits)) if i not in picked[:3]]
    return [hits[i] for i in order][:k]


class RerankIndex(HybridIndex):
    def search_dense_rerank(self, question: str, k: int = 5) -> list[Hit]:
        return llm_rerank(question, self.search(question, 10), k)

    def search_hybrid_rerank(self, question: str, k: int = 5) -> list[Hit]:
        return llm_rerank(question, self.search_hybrid(question, 10), k)
