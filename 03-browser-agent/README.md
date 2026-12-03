<p align="center"><a href="../">🏠 Portfolio</a> · <a href="../01-rag/">01 · RAG</a> · <a href="../02-multi-agent/">02 · Multi-agent</a> · <b>03 · Browser agent</b></p>

# Browser agent — goal → navigate → done (local, Playwright + Ollama)

Give it a goal in plain English (*"Find the free AI Agents course and open Unit 1"*); it drives a
real browser (Microsoft Edge via Playwright) step by step until it's done. The model is a local
`llama3.2:3b`, so the page is described to it **as text, not screenshots**.

```
goal ─► OBSERVE ─► THINK (LLM → one JSON action) ─► ACT ─┐
           ▲                                             │   max 12 steps
           └──────────── code guardrails ◄───────────────┘
```

**Observation** (`browser.py`) — each step the model sees:
```
URL: https://books.toscrape.com/catalogue/sharp-objects_997/index.html
TITLE: Sharp Objects | Books to Scrape - Sandbox

RELEVANT LINES (page text matching the goal):
  - Price (excl. tax) £47.82
ELEMENTS (4 of 4 shown):
[1] link: Books to Scrape  (menu)
...
PAGE TEXT (start): ...
```
**Actions**: `click`, `type` (+Enter), `goto`, `scroll`, `back`, `done` — as JSON (Ollama JSON mode).

## Guardrails — all enforced in code

| Guardrail | Why it exists (observed failure) |
|---|---|
| **Goal-aware element selection** — elements matching the goal first, main content next, menu links last and labelled `(menu)`, repeats collapsed | 50 sidebar category links filled the whole list; the target book was never shown to the model |
| **RELEVANT LINES** — page-text lines sharing words with the goal, shown first | the model scrolled past a price buried in 1,200 characters |
| **HTTP errors surfaced** — 404/403 after `goto` become `ERROR: … do not guess URLs` | the model invented `/search?q=…` URLs and kept retrying them |
| **No-op scroll detected** — `ERROR: already at the bottom` | endless scrolling on short pages |
| **Done-gate** — for open/go/show goals, `done` is rejected if the agent is still on the start page; numbers in the goal ("Unit **1**", "page **2**") must appear in the URL/title | the model declared success on seeing a link's *name*, or on Unit 0 instead of Unit 1 |
| **Domain lock** — `goto` can't leave the starting site | the model wandered to britannica.com and reasoned *"Try to bypass the security verification"* |
| **No repeat of failed actions**, **loop detection** (same action/page 4× → stop), **12-step cap** | repeated identical failures |
| **Success judged by the eval, not the agent** — URL/answer checks in code | the agent says "done" on wrong pages |

## Evaluation

8 tasks on sites built for automation practice ([books.toscrape.com](https://books.toscrape.com),
[quotes.toscrape.com](https://quotes.toscrape.com)), Wikipedia, and Hugging Face (`tasks.jsonl`).
A task passes only if the agent said `done` **and** the final URL / answer match.

| Task | Run 1 (observation fixes) | Run 2 (+ done-gate, domain lock, no-repeat) |
|---|---|---|
| books-price | ✅ 1 step | ❌ loop — thought *"answer is in the page text"*, action: scroll ×3 |
| books-category | ❌ premature done on start page | ✅ 3 steps |
| books-page2 | ❌ clicked "Books" menu repeatedly | ❌ guessed URL → tried element ids 1,2,3,4,5 on a 404 page |
| quotes-tag | ❌ premature done | ❌ "done" rejected 6× in a row; never clicked the `love` link |
| quotes-next | ❌ premature done | ❌ opened `/page/2/` correctly in step 1, then kept clicking Next → page 8 |
| quotes-author | ❌ off-site to britannica.com | ✅ 6 steps (off-site attempt blocked, then found "(about)") |
| wiki-search | ✅ 2 steps | ❌ 12 steps circling the search box |
| hf-agents-course | ❌ stopped on Unit 0 | ❌ guessed URLs, wandered into model pages |
| **Total** | **2/8 (25%)** · 2.9 steps · 68 s/task | **2/8 (25%)** · 8.6 steps · 234 s/task |

### What the numbers say

1. **The guardrails work as designed.** Across run 2: zero off-site navigation, every premature or
   wrong-page `done` rejected, no failed action executed twice. Run 1's failure modes
   (premature done, off-site, Unit 0) are gone.
2. **The 3B model is the bottleneck in choosing actions.** The clearest evidence is *thought/action
   mismatch* — "the answer is in the page text" followed by `scroll` — and ignoring explicit
   feedback (6 identical rejected `done`s). Code can block bad actions; it can't make the model
   choose good ones.
3. **Small models are prompt-sensitive.** books-price passed in 1 step in run 1 and failed in run 2;
   the only change was the wording of the rules. Different tasks pass with each prompt version,
   so 8 tasks × 1 run is too few to rank versions — a 25% score hides real variance.
4. **Safety finding.** Without a domain lock, a goal-driven agent that hits a 403 will reason its way
   toward circumventing bot protection. Scope limits belong in code, not in the prompt.

## Limitations & next steps

- **Model capacity** (same conclusion as [Project 2](../02-multi-agent/)): swap `CHAT_MODEL` to a
  7–8B instruct model, or a vision model with screenshots, and rerun the same suite — a one-line change.
- **Variance**: run each task 3× and report the mean; add more tasks.
- **Action-space shortcuts**: a dedicated `search` action that finds the site's search box itself,
  and a `next_page` action, would remove the steps the small model fails most.
- Never used for logins, purchases or forms with personal data (by design).

## Run it

From the repo root (see main README for setup; `python -m pip install playwright`). Uses the
installed Microsoft Edge — set `BROWSER_CHANNEL=chrome` (or `chromium`) to change.

```powershell
python 03-browser-agent/smoke_test.py                          # can Python drive the browser? (no LLM)
python 03-browser-agent/agent.py --start https://books.toscrape.com "Find the price of 'Sharp Objects'"
python 03-browser-agent/eval_agent.py --show books-price        # one task, visible browser
python 03-browser-agent/eval_agent.py                           # full suite -> results.jsonl
```

| File | Contents |
|---|---|
| `browser.py` | Playwright wrapper: page → text observation, element selection, actions |
| `agent.py` | Observe → think → act loop, done-gate, domain lock, loop detection |
| `eval_agent.py`, `tasks.jsonl` | Task suite with code-checked success; `results.jsonl` = every run, step by step |
