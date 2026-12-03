"""Step 3 — semantic search, from scratch with numpy.

    python 01-rag/search.py                      # interactive
    python 01-rag/search.py "paternity leave"    # one-off query

How it works:
  1. embed the question (with the "search_query: " prefix)
  2. similarity = dot product of the question vector with every chunk vector.
     All vectors are unit-length, so the dot product IS cosine similarity:
     1.0 = same direction (same meaning), ~0 = unrelated.
  3. sort, return the top k.

That's it — a vector database (Chroma, pgvector, FAISS...) does the same thing,
just with indexes that stay fast at millions of chunks. At 171 chunks, a
plain matrix multiply takes well under a millisecond.
"""
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from llm import embed  # noqa: E402

QUERY_PREFIX = "search_query: "   # pairs with "search_document: " used in ingest.py


@dataclass
class Hit:
    score: float
    chunk: dict      # id, section, title, part, page, text


class Index:
    def __init__(self, folder: Path = HERE / "index"):
        self.vectors = np.load(folder / "vectors.npy")                       # shape (171, 768)
        self.chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))

    def embed_query(self, question: str) -> np.ndarray:
        q = np.array(embed([QUERY_PREFIX + question])[0], dtype=np.float32)
        return q / np.linalg.norm(q)

    def search_vector(self, q: np.ndarray, k: int = 5) -> list[Hit]:
        scores = self.vectors @ q                   # (171, 768) @ (768,) -> 171 similarities
        top = np.argsort(-scores)[:k]               # indices of the k highest scores
        return [Hit(float(scores[i]), self.chunks[i]) for i in top]

    def search(self, question: str, k: int = 5) -> list[Hit]:
        return self.search_vector(self.embed_query(question), k)


def show(hits: list[Hit]):
    for rank, h in enumerate(hits, 1):
        c = h.chunk
        body = c["text"].split("\n", 2)[-1]          # skip the 2 header lines
        print(f"{rank}. [{h.score:.3f}] Section {c['section']} — {c['title']}  (p.{c['page']}, {c['id']})")
        print(f"      {body[:160]}...")


def main():
    index = Index()
    queries = sys.argv[1:] or iter(lambda: input("\nQuestion (blank to quit): ").strip(), "")
    for q in queries:
        t = time.time()
        hits = index.search(q)
        print(f"\nTop {len(hits)} for: {q!r}  ({(time.time() - t) * 1000:.0f} ms incl. embedding)")
        show(hits)


if __name__ == "__main__":
    main()
