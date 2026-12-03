"""Project 3 — the browser agent loop:  goal -> (observe -> think -> act)* -> done

    python 03-browser-agent/agent.py "find the free AI agents course on Hugging Face and open unit 1"
    python 03-browser-agent/agent.py --start https://books.toscrape.com "find the price of 'Sharp Objects'"

Guardrails (all in code — lessons from Project 2):
  * the model must reply in a fixed JSON schema (Ollama JSON mode)
  * element ids are validated; an invalid action becomes an error message the model sees next step
  * loop detection: the same action on the same page 3x -> warn, 4x -> stop
  * hard step limit; every step logged so a failed run can be debugged
"""
import json
import re
import sys
import time
from urllib.parse import urlparse
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from llm import ask        # noqa: E402
from browser import Browser  # noqa: E402

MAX_STEPS = 12

SYSTEM = """You control a web browser to complete the user's goal. Each turn you see the current page:
its URL, RELEVANT LINES (page text that matches the goal), a numbered list of clickable/typable
ELEMENTS ("(menu)" marks navigation links), and the start of the page text.

Reply with ONE action as JSON:
  {"thought": "<short reasoning>", "action": "click",  "id": <element number>}
  {"thought": "...", "action": "type",   "id": <input element number>, "text": "<text to type>"}   (presses Enter)
  {"thought": "...", "action": "goto",   "url": "<full url>"}
  {"thought": "...", "action": "scroll"}            (see more of a long page)
  {"thought": "...", "action": "back"}
  {"thought": "...", "action": "done",   "answer": "<result for the user>"}

Rules:
- Only use element numbers that appear in the CURRENT list.
- Click links. Do NOT make up URLs.
- Two kinds of goal:
  * INFORMATION goals ("find the price", "tell me the year"): reply "done" once the answer is visible.
  * NAVIGATION goals ("open", "go to", "show"): you must CLICK the matching link first. Seeing a link's
    name is NOT enough. Reply "done" only after the requested page itself is open.
- Stay on the current website.
- If an action failed, try something different."""


@dataclass
class Step:
    n: int
    url: str
    action: dict
    result: str
    seconds: float


@dataclass
class Run:
    goal: str
    steps: list[Step] = field(default_factory=list)
    answer: str | None = None
    status: str = "running"      # done | max_steps | loop | error
    final_url: str = ""


def _history(run: Run) -> str:
    if not run.steps:
        return "(none yet)"
    out = []
    for s in run.steps[-6:]:                      # last 6 steps keep the prompt small
        a = {k: v for k, v in s.action.items() if k != "thought"}
        out.append(f"{s.n}. {json.dumps(a)} -> {s.result}")
    return "\n".join(out)


def decide(goal: str, observation: str, run: Run, warning: str = "") -> dict:
    prompt = (f"GOAL: {goal}\n\nPREVIOUS ACTIONS:\n{_history(run)}\n\n"
              f"CURRENT PAGE:\n{observation}\n")
    if warning:
        prompt += f"\nWARNING: {warning}\n"
    prompt += (f"\nGOAL (again): {goal}\n"
               "Check: if this is an information goal and the answer is in RELEVANT LINES or PAGE TEXT, reply "
               "\"done\" with the answer. If it is a navigation goal, reply \"done\" only if the URL/TITLE show "
               "the requested page is open; otherwise click the matching link.\nYour next action (JSON):")
    raw = ask(prompt, system=SYSTEM, json_mode=True)
    try:
        action = json.loads(raw)
        if not isinstance(action, dict) or "action" not in action:
            raise ValueError
    except ValueError:
        action = {"action": "invalid", "raw": raw[:200]}
    return action


_NAV_GOAL = re.compile(r"^\s*(open|go|show|navigate|visit|take me)\b|\b(and|then) open\b", re.I)


def _site(url: str) -> str:
    host = urlparse(url if "://" in url else "https://" + url).hostname or ""
    return ".".join(host.split(".")[-2:])


def check_done(goal: str, run: "Run", browser: Browser) -> str:
    """Code-level gate on the model's "done". Returns an error message, or "" if accepted."""
    if not _NAV_GOAL.search(goal):
        return ""                                           # information goal: trust + verify answer later
    moved = any(not s.result.startswith("ERROR") and s.action.get("action") in ("click", "goto", "type")
                for s in run.steps)
    if not moved:
        return ("this is a navigation goal and you have not opened any page yet — seeing a link is not "
                "enough. Click the link that matches the goal")
    if browser.page.url.rstrip("/") == browser.start_url.rstrip("/"):
        return ("you are still on the start page — the requested page is not open yet. "
                "Click the link that matches the goal")
    here = (browser.page.url + " " + browser.page.title()).lower()
    for n in re.findall(r"\b\d+\b", goal):
        if not re.search(rf"(?<!\d){n}(?!\d)", here):
            return (f"the goal mentions '{n}' but the current page (URL: {browser.page.url}) does not — "
                    f"you are not on the requested page yet. Find and click the link for it")
    return ""


def execute(browser: Browser, a: dict) -> str:
    kind = str(a.get("action", "")).lower()
    try:
        if kind == "click":
            label = next((e["label"] for e in browser.elements if e["id"] == int(a["id"])), "?")
            browser.click(int(a["id"]))
            return f"clicked [{a['id']}] '{label[:40]}'"
        if kind == "type":
            browser.type(int(a["id"]), str(a.get("text", "")))
            return f"typed '{a.get('text', '')}' into [{a['id']}]"
        if kind == "goto":
            if _site(str(a["url"])) != _site(browser.start_url):
                return (f"ERROR: blocked — {a['url']} is outside the site you were given "
                        f"({_site(browser.start_url)}). Stay on this website")
            browser.goto(str(a["url"]))
            return f"opened {a['url']}"
        if kind == "scroll":
            browser.scroll()
            return "scrolled down"
        if kind == "back":
            browser.back()
            return "went back"
        if kind == "invalid":
            return f"ERROR: reply was not valid action JSON: {a.get('raw')!r}"
        return f"ERROR: unknown action {kind!r}"
    except (KeyError, TypeError, ValueError) as e:
        return f"ERROR: {e}"
    except Exception as e:                        # navigation timeouts etc. — report, don't crash
        return f"ERROR: {type(e).__name__}: {str(e).splitlines()[0][:120]}"


def run_agent(goal: str, start_url: str = "https://www.google.com", headless: bool = False,
              browser: Browser | None = None, verbose: bool = True) -> Run:
    own = browser is None
    browser = browser or Browser(headless=headless)
    run = Run(goal)
    seen: dict[tuple, int] = {}
    failed: set[str] = set()
    try:
        browser.start_url = start_url
        browser.goto(start_url)
        for n in range(1, MAX_STEPS + 1):
            t0 = time.time()
            obs = browser.observe(goal)
            url = browser.page.url
            warning = ""
            last = run.steps[-1] if run.steps else None
            if last and last.result.startswith("ERROR"):
                warning = f"your last action failed: {last.result}"
            action = decide(goal, obs, run, warning)

            # loop detection (code, not LLM)
            key = (url, json.dumps({k: v for k, v in action.items() if k != "thought"}, sort_keys=True))
            seen[key] = seen.get(key, 0) + 1
            if seen[key] >= 4:
                run.status = "loop"
                if verbose:
                    print(f"  ✗ stopped: repeated {action.get('action')} on the same page 4 times")
                break
            if seen[key] == 3:
                action = decide(goal, obs, run, "You have repeated the same action 3 times and it is not "
                                               "working. Choose a DIFFERENT action.")

            if str(action.get("action")).lower() == "done":
                problem = check_done(goal, run, browser)
                if problem:                                 # GATE: reject premature "done"
                    run.steps.append(Step(n, url, action, f"ERROR: not done — {problem}", time.time() - t0))
                    if verbose:
                        print(f"  {n:>2}. ✗ 'done' rejected: {problem[:90]}")
                    continue
                run.answer, run.status = str(action.get("answer", "")), "done"
                run.steps.append(Step(n, url, action, "done", time.time() - t0))
                if verbose:
                    print(f"  {n:>2}. DONE ({time.time() - t0:.0f}s) — {action.get('thought', '')[:90]}")
                break

            akey = json.dumps({k: v for k, v in action.items() if k not in ("thought",)}, sort_keys=True)
            if akey in failed and action.get("action") in ("goto", "click", "type"):
                result = "ERROR: you already tried exactly this and it failed — do something different"
            else:
                result = execute(browser, action)
                if result.startswith("ERROR") and action.get("action") in ("goto", "click", "type"):
                    failed.add(akey)
            run.steps.append(Step(n, url, action, result, time.time() - t0))
            if verbose:
                print(f"  {n:>2}. {result}  ({time.time() - t0:.0f}s)\n      thought: {str(action.get('thought', ''))[:100]}")
        else:
            run.status = "max_steps"
        run.final_url = browser.page.url
    except Exception as e:
        run.status, run.answer = "error", f"{type(e).__name__}: {e}"
    finally:
        if own:
            browser.close()
    return run


def main():
    args = sys.argv[1:]
    start = "https://www.google.com"
    if "--start" in args:
        i = args.index("--start")
        start = args[i + 1]
        del args[i:i + 2]
    headless = "--headless" in args
    args = [a for a in args if a != "--headless"]
    goal = " ".join(args) or input("Goal: ")
    print(f"\nGOAL: {goal}\nSTART: {start}\n")
    t0 = time.time()
    run = run_agent(goal, start, headless=headless)
    print(f"\n{'=' * 70}\nstatus: {run.status}   steps: {len(run.steps)}   time: {time.time() - t0:.0f}s")
    print(f"final page: {run.final_url}")
    if run.answer:
        print(f"answer: {run.answer}")


if __name__ == "__main__":
    main()
