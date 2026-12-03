"""Step 1 sanity check: can we talk to a local model, and embed text?"""
import time
from config import CHAT_MODEL, EMBED_MODEL
from llm import ask, embed

t = time.time()
print(f"[{CHAT_MODEL}] {ask('Explain RAG in one sentence.')}")
print(f"  ({time.time() - t:.1f}s)")

vec = embed(["Hello, embeddings!"])[0]
print(f"\n[{EMBED_MODEL}] text -> vector of {len(vec)} numbers: {[round(x, 3) for x in vec[:5]]} ...")
