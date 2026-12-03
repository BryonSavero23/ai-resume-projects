"""Project 2 — the agents (graph nodes). Wiring is in graph.py.

Each node is a plain function: it receives the shared State and returns ONLY the
keys it wants to update. LangGraph merges the updates into the state.

  planner      1 LLM call   split a messy question into focused sub-questions
  worker       1 LLM call   (runs once per sub-question, in parallel) = Project 1's RAG
  synthesizer  1 LLM call   merge worker findings into one cited answer
  judge        1 LLM call   + a deterministic citation check; can send it back once
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "01-rag"))
from llm import ask                       # noqa: E402
from answer import NOT_FOUND, rag_answer  # noqa: E402  (Project 1, reused as a tool)
from search import Index                  # noqa: E402

MAX_SUBQUESTIONS = 4
MAX_ATTEMPTS = 2          # synthesizer runs at most twice (1 retry after judge feedback)

_index = None


def index() -> Index:
    global _index
    if _index is None:
        _index = Index()
    return _index


def _log(name: str, t0: float, msg: str) -> list[str]:
    return [f"[{name} {time.time() - t0:5.1f}s] {msg}"]


# ------------------------------------------------------------------ planner
PLANNER_PROMPT = """You plan research on Malaysia's Employment Act 1955.

List each separate issue the employee raises in THEIR message below. For each issue give:
- "quote": the exact words from the message that raise it (copy them character for character)
- "question": one short research question about that issue, keeping their specific situation

Never add issues the employee did not raise. A message about one thing has exactly 1 issue.
At most {max_n} issues.

Employee's message: "{question}"

Reply as JSON: {{"issues": [{{"quote": "...", "question": "..."}}]}}"""


_CONTRACTIONS = {"i'm": "i am", "can't": "cannot", "won't": "will not", "hasn't": "has not",
                 "didn't": "did not", "doesn't": "does not", "don't": "do not", "isn't": "is not",
                 "haven't": "have not", "i've": "i have", "it's": "it is", "wasn't": "was not"}
_FILLER = {"i", "am", "my", "me", "the", "a", "an", "to", "and", "of", "is", "on", "in", "for", "has", "not"}


def _norm(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))
    return " ".join(_CONTRACTIONS.get(w, w) for w in words).split()


def grounded(quote: str, message: str, min_overlap: float = 0.6) -> bool:
    """True if most of the quote's meaningful words really occur in the user's message."""
    q = [w for w in _norm(quote) if w not in _FILLER]
    m = set(_norm(message))
    return bool(q) and sum(w in m for w in q) / len(q) >= min_overlap


def split_clauses(message: str) -> list[str]:
    """Rule-based fallback plan: one sub-question per clause of the user's own message."""
    parts = re.split(r"[,.;?!]|\band\b|\bbut\b", message)
    generic = re.compile(r"^(what|how) (are|is|about) (my|the) (rights|options|situation)$", re.I)
    clauses = [c.strip() for c in parts if len(c.split()) >= 2 and not generic.match(c.strip())]
    return [f'Employment Act rules relevant to: "{c}"' for c in clauses][:MAX_SUBQUESTIONS]


def planner(state: dict) -> dict:
    t0 = time.time()
    q = state["question"]
    try:
        raw = ask(PLANNER_PROMPT.format(question=q, max_n=MAX_SUBQUESTIONS), json_mode=True)
        issues = json.loads(raw)["issues"]
        subs, dropped = [], []
        for it in issues:
            quote, sub = str(it.get("quote", "")), str(it.get("question", "")).strip()
            # GROUNDING CHECK (code, not LLM): the quote must really be in the user's message.
            # This kills invented / copied-from-examples sub-questions.
            if grounded(quote, q) and len(sub) > 5:
                subs.append(sub)
            else:
                dropped.append(sub or quote)
        subs = list(dict.fromkeys(subs))[:MAX_SUBQUESTIONS]
        if not subs:
            raise ValueError(f"no grounded issues (dropped {dropped})")
        note = f"{len(subs)} sub-question(s): " + " | ".join(subs)
        if dropped:
            note += f"   [dropped ungrounded: {dropped}]"
    except Exception as e:                                             # FAILURE HANDLING:
        clauses = split_clauses(q)
        subs = clauses if len(clauses) >= 2 else [q]
        how = f"split into {len(subs)} clauses" if len(subs) > 1 else "answer the question as-is"
        note = f"plan failed ({e!r}) -> fallback: {how}: " + " | ".join(subs)
    return {"sub_questions": subs, "trace": _log("planner", t0, note)}


# ------------------------------------------------------------------ worker
def worker(task: dict) -> dict:
    """Receives ONLY its own sub-question (via Send), not the whole state."""
    t0, sq = time.time(), task["sub_question"]
    try:
        answer, hits = rag_answer(sq, index())
        sources = {}
        for h in hits:
            sources.setdefault(h.chunk["section"].upper(), []).append(h.chunk["text"])
        finding = {"sub_question": sq, "answer": answer, "ok": NOT_FOUND not in answer,
                   "sections": sorted({h.chunk["section"] for h in hits}),
                   "sources": {k: "\n".join(v) for k, v in sources.items()}}
        note = f"{'ok' if finding['ok'] else 'not covered'}: {sq}"
    except Exception as e:                                             # FAILURE HANDLING:
        finding = {"sub_question": sq, "answer": "", "ok": False, "sections": [], "error": repr(e)}
        note = f"FAILED ({e!r}): {sq}"
    # findings uses an `operator.add` reducer, so parallel workers append instead of overwrite
    return {"findings": [finding], "trace": _log("worker", t0, note)}


# ------------------------------------------------------------------ synthesizer
SYNTH_SYSTEM = f"""You write the final reply to an employee in Malaysia, using ONLY the research notes given.
- No greeting or sign-off. Start directly with the answer.
- Address each part of their message, in order, in plain English.
- Keep every [Section X] citation from the notes next to the fact it supports. Never invent sections.
- Only say something "isn't covered by the Act" if a note explicitly says "{NOT_FOUND}" or failed.
- Copy numbers (days, rates, hours) exactly as they appear in the notes. State each rule as
  written. Do NOT calculate, extrapolate, or give worked examples with new numbers.
- No more than 8 sentences. End with: "This is general information, not legal advice." """


NO_RESEARCH = "Sorry — I couldn't look this up right now (every research step failed). Please try again."


def synthesizer(state: dict) -> dict:
    t0 = time.time()
    if not any(f["answer"] for f in state["findings"]):
        # FAILURE HANDLING: nothing to ground an answer on -> don't let the LLM improvise
        return {"draft": NO_RESEARCH, "attempts": MAX_ATTEMPTS,
                "trace": _log("synthesizer", t0, "all workers failed -> safe fallback, no LLM call")}
    notes = "\n\n".join(
        f"Research note {i}: {f['sub_question']}\n"
        + (f["answer"] if f["answer"] else "(research failed — no information)")
        for i, f in enumerate(state["findings"], 1)
    )
    prompt = f"Employee's message: \"{state['question']}\"\n\n{notes}\n\nWrite the reply."
    verdict = state.get("verdict") or {}
    if verdict and not verdict.get("pass"):
        prompt += f"\n\nYour previous draft was rejected by a reviewer: {verdict.get('issues')}\nFix these issues."
    draft = ask(prompt, system=SYNTH_SYSTEM)
    attempts = state.get("attempts", 0) + 1
    return {"draft": draft, "attempts": attempts,
            "trace": _log("synthesizer", t0, f"draft #{attempts} ({len(draft.split())} words)")}


# ------------------------------------------------------------------ judge
JUDGE_PROMPT = """You check a reply to an employee against a checklist. Be lenient: only fail for real errors.

Sub-questions that must each be addressed:
{checklist}

Research notes (the only allowed facts):
{notes}

Reply:
\"\"\"{draft}\"\"\"

FAIL only if:
(a) a sub-question above is not mentioned AT ALL in the reply, or
(b) a number in the reply (days, hours, rate) contradicts the research notes.
Saying "the Act does not cover this" COUNTS as addressing a sub-question.
Do NOT ask for information that is not in the research notes. Do NOT judge style or length.

Reply as JSON: {{"pass": true or false, "issues": "one short sentence, or empty if pass"}}"""

_CITE = re.compile(r"Section\s+(\d{1,3}[A-Z]{0,2}|First Schedule)", re.I)

_UNITS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen " \
         "fifteen sixteen seventeen eighteen nineteen".split()
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_WORDNUM = re.compile(r"\b(" + "|".join(list(_TENS) + _UNITS) + r")(?:[-\s](" + "|".join(_UNITS[1:10]) + r"))?\b", re.I)


def numbers_in(text: str) -> set[str]:
    """Every number in the text as a digit string, ignoring section refs and the year 1955.
    'ninety-eight' -> '98', 'one and a half' -> '1.5', 'RM4,000' -> '4000'."""
    t = re.sub(r"\[?Section[^\]\n]*\]?|Employment Act 1955|\(\w{1,4}\)", " ", text, flags=re.I)
    t = re.sub(r"\bone and (a )?half\b", " 1.5 ", t, flags=re.I)

    def w2n(m):
        a, b = m.group(1).lower(), (m.group(2) or "").lower()
        val = _TENS.get(a, _UNITS.index(a) if a in _UNITS else 0) + (_UNITS.index(b) if b else 0)
        return f" {val} "
    t = _WORDNUM.sub(w2n, t)
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", t)}


def judge(state: dict) -> dict:
    t0, draft = time.time(), state["draft"]
    if draft == NO_RESEARCH:
        return {"verdict": {"pass": True, "issues": ""}, "trace": _log("judge", t0, "skipped (fallback reply)")}

    # 1) deterministic check — free, and catches the classic RAG failure: invented citations
    allowed = {s.upper() for f in state["findings"] for s in f["sections"]}
    cited = {c.upper() for c in _CITE.findall(draft)}
    bad = sorted(cited - allowed)
    usable = [f for f in state["findings"] if f["ok"]]
    issues = []
    if bad:
        issues.append(f"cites sections that were never retrieved: {bad}")
    if usable and not cited:
        issues.append("no [Section X] citations at all")
    # citation accuracy: each number must appear in the text of the section cited in ITS sentence
    source_text = {}
    for f in state["findings"]:
        for sec, txt in f.get("sources", {}).items():
            source_text[sec] = source_text.get(sec, "") + "\n" + txt
    for sentence in re.split(r"(?<=[.!?])\s+", draft):
        secs = {c.upper() for c in _CITE.findall(sentence)} & set(source_text)
        nums = numbers_in(sentence) - {"1", "2"}
        if secs and nums:
            in_sources = set().union(*(numbers_in(source_text[x]) for x in secs))
            wrong = sorted(nums - in_sources, key=float)
            if wrong:
                issues.append(f"{wrong} does not appear in cited Section {'/'.join(sorted(secs))} — cite the section it comes from")
    note_text = " ".join(f["answer"] for f in state["findings"])
    invented = sorted(numbers_in(draft) - numbers_in(note_text) - {"1", "2"}, key=float)
    if invented:
        issues.append(f"numbers not found in the research notes: {invented} — state the rule as written")

    # 2) LLM check — semantic: completeness + unsupported claims
    notes = "\n".join(f"- {f['sub_question']}: {f['answer'] or '(failed)'}" for f in state["findings"])
    try:
        checklist = "\n".join(f"{i}. {q}" for i, q in enumerate(state["sub_questions"], 1))
        v = json.loads(ask(JUDGE_PROMPT.format(checklist=checklist, notes=notes, draft=draft),
                           json_mode=True))
        if not v.get("pass", True) and v.get("issues"):
            iss = v["issues"]
            issues.append("; ".join(map(str, iss)) if isinstance(iss, list) else str(iss))
    except Exception as e:                                             # FAILURE HANDLING:
        issues_note = f"(LLM judge unavailable: {e!r}; relying on citation check)"
        return {"verdict": {"pass": not issues, "issues": "; ".join(issues)},
                "trace": _log("judge", t0, issues_note)}

    verdict = {"pass": not issues, "issues": "; ".join(issues)}
    note = "PASS" if verdict["pass"] else f"FAIL: {verdict['issues']}"
    if not verdict["pass"] and state.get("attempts", 0) >= MAX_ATTEMPTS:
        note += "  (out of retries -> returning best draft with warning)"
    return {"verdict": verdict, "trace": _log("judge", t0, note)}
