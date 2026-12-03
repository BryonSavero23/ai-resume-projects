"""Step 2b — embed every chunk and save the index to disk.

Run from the repo root:   python 01-rag/ingest.py

Output (01-rag/index/, git-ignored because it can be rebuilt):
  chunks.json   the chunk text + metadata (section, title, page...)
  vectors.npy   one embedding row per chunk, same order as chunks.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))           # so we can import llm.py / config.py
from config import EMBED_MODEL                  # noqa: E402
from llm import embed                           # noqa: E402
from chunking import chunk_pdf                  # noqa: E402

PDF = HERE / "data" / "Akta Kerja 1955 (Akta 265)_0.pdf"
INDEX = HERE / "index"
BATCH = 16

# nomic-embed-text was trained with task prefixes: documents and queries get
# different prefixes so they land in compatible spots of the vector space.
# (We'll use "search_query: " in step 3.) Forgetting this silently hurts recall.
DOC_PREFIX = "search_document: "


def main():
    chunks = chunk_pdf(str(PDF))
    print(f"Chunked {PDF.name}: {len(chunks)} chunks")

    t0, vectors = time.time(), []
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i + BATCH]
        vectors += embed([DOC_PREFIX + c.text for c in batch])
        print(f"  embedded {min(i + BATCH, len(chunks))}/{len(chunks)}", end="\r")
    print(f"\nEmbedded with {EMBED_MODEL} in {time.time() - t0:.1f}s")

    v = np.array(vectors, dtype=np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)   # unit length -> dot product == cosine similarity

    INDEX.mkdir(exist_ok=True)
    np.save(INDEX / "vectors.npy", v)
    (INDEX / "chunks.json").write_text(
        json.dumps([c.to_dict() for c in chunks], ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"Saved index: {v.shape[0]} vectors x {v.shape[1]} dims -> {INDEX}")


if __name__ == "__main__":
    main()
