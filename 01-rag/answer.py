"""Step 4 — retrieval-augmented generation: answer with citations.

    python 01-rag/answer.py                          # interactive
    python 01-rag/answer.py "paternity leave days?"  # one-off
    python 01-rag/answer.py --no-rag "..."           # same model, NO retrieval (to compare)

The "G" in RAG is just prompt engineering:
  * put the retrieved chunks in the prompt, each labelled with its section
  * tell the model to answer ONLY from them, cite sections, and say so when
    the answer isn't there (this is what stops "Recreational Adaptive Golf")
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from llm import ask          # noqa: E402
from search import Index     # noqa: E402

TOP_K = 5
NOT_FOUND = "The Employment Act 1955 does not cover this."

SYSTEM = f"""You answer questions about Malaysia's Employment Act 1955 for ordinary employees.

Rules:
- Use ONLY the numbered sources provided. Never use outside knowledge.
- After every fact, cite its section in square brackets, e.g. [Section 60E].
- Quote exact numbers (days, hours, rates) as written in the source.
- If the sources do not contain the answer, reply exactly: "{NOT_FOUND}"
- Be concise: 2-5 sentences, plain English, no legal jargon where avoidable."""


def build_prompt(question: str, hits) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        c = h.chunk
        body = c["text"].split("\n", 2)[-1]
        blocks.append(f"[Source {i}] Section {c['section']} — {c['title']}\n{body}")
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"


def rag_answer(question: str, index: Index, k: int = TOP_K) -> tuple[str, list]:
    hits = index.search(question, k)
    return ask(build_prompt(question, hits), system=SYSTEM), hits


def main():
    args = sys.argv[1:]
    no_rag = "--no-rag" in args
    args = [a for a in args if a != "--no-rag"]
    index = None if no_rag else Index()

    questions = args or iter(lambda: input("\nQuestion (blank to quit): ").strip(), "")
    for q in questions:
        t = time.time()
        if no_rag:
            print("\n[no retrieval]\n" + ask(f"Under Malaysia's Employment Act 1955: {q}"))
        else:
            answer, hits = rag_answer(q, index)
            print("\n" + answer)
            print("\nRetrieved:", ", ".join(f"§{h.chunk['section']} ({h.score:.2f})" for h in hits))
        print(f"({time.time() - t:.1f}s)")


if __name__ == "__main__":
    main()
