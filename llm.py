"""Thin wrapper around Ollama used by all projects."""
import re
import ollama
from config import CHAT_MODEL, EMBED_MODEL

_THINK = re.compile(r"<think>.*?</think>", re.S)


def ask(prompt: str, system: str | None = None, model: str = CHAT_MODEL,
        temperature: float = 0.0, num_ctx: int = 4096, json_mode: bool = False) -> str:
    """Send one prompt, return the answer text (any <think>…</think> reasoning stripped).

    temperature=0  -> deterministic, factual answers (what we want for RAG + evals)
    num_ctx=4096   -> Ollama's default context window is small; retrieved chunks
                      would get silently cut off without raising it.
    json_mode=True -> Ollama constrains output to valid JSON (agents need structured output).
    """
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    text = ollama.chat(model=model, messages=messages,
                       format="json" if json_mode else None,   # forces syntactically valid JSON
                       options={"temperature": temperature, "num_ctx": num_ctx}).message.content
    text = _THINK.sub("", text)
    if "</think>" in text:            # opening tag sometimes missing
        text = text.split("</think>", 1)[1]
    return text.strip()


def embed(texts: list[str], model: str = EMBED_MODEL) -> list[list[float]]:
    """Turn a list of texts into a list of embedding vectors."""
    return ollama.embed(model=model, input=texts).embeddings
