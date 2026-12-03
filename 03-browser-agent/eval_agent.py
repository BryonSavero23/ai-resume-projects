"""Measure the browser agent on a fixed task suite — success is checked in CODE,
never by trusting the agent's own "done" (an agent can claim success on the wrong page).

    python 03-browser-agent/eval_agent.py               # all tasks, browser hidden
    python 03-browser-agent/eval_agent.py --show        # watch the browser
    python 03-browser-agent/eval_agent.py books-price   # just one task

A task passes only if the agent said "done" AND every url_contains / answer_contains check holds.
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from agent import run_agent   # noqa: E402
from browser import Browser   # noqa: E402
from config import CHAT_MODEL  # noqa: E402


def check(task: dict, run) -> tuple[bool, str]:
    if run.status != "done":
        return False, f"agent stopped: {run.status}"
    for s in task.get("url_contains", []):
        if s.lower() not in run.final_url.lower():
            return False, f"wrong page (wanted '{s}' in URL, got {run.final_url})"
    for s in task.get("answer_contains", []):
        if s.lower() not in (run.answer or "").lower():
            return False, f"wrong answer (wanted '{s}', got {run.answer!r})"
    return True, "ok"


def main():
    args = sys.argv[1:]
    show = "--show" in args
    ids = [a for a in args if not a.startswith("--")]
    tasks = [json.loads(l) for l in (HERE / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if ids:
        tasks = [t for t in tasks if t["id"] in ids]

    browser = Browser(headless=not show)
    rows, t_all = [], time.time()
    try:
        for t in tasks:
            print(f"\n### {t['id']}: {t['goal']}")
            t0 = time.time()
            run = run_agent(t["goal"], t["start"], browser=browser)
            ok, why = check(t, run)
            secs = time.time() - t0
            print(f"  -> {'PASS' if ok else 'FAIL'} ({len(run.steps)} steps, {secs:.0f}s) {'' if ok else why}")
            rows.append({"id": t["id"], "pass": ok, "why": why, "status": run.status, "steps": len(run.steps),
                         "seconds": round(secs), "answer": run.answer, "final_url": run.final_url,
                         "actions": [{k: v for k, v in s.action.items() if k != "thought"} | {"result": s.result}
                                     for s in run.steps]})
    finally:
        browser.close()

    n = len(rows)
    passed = sum(r["pass"] for r in rows)
    print(f"\n{'=' * 70}\n{CHAT_MODEL}: {passed}/{n} tasks passed ({passed / n:.0%})  |  "
          f"avg {sum(r['steps'] for r in rows) / n:.1f} steps, {sum(r['seconds'] for r in rows) / n:.0f}s per task  |  "
          f"total {time.time() - t_all:.0f}s")
    for r in rows:
        print(f"  {'✅' if r['pass'] else '❌'} {r['id']:18s} {r['steps']:>2} steps  {r['why'] if not r['pass'] else ''}")
    with open(HERE / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "model": CHAT_MODEL,
                            "passed": passed, "n": n, "tasks": rows}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
