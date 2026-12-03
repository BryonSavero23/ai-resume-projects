"""Project 3 — the browser "body": turn a web page into text an LLM can act on.

A 3B model can't read screenshots, so each step we describe the page as:
  * URL + title
  * a NUMBERED list of the visible interactive elements (links, buttons, inputs)
  * the start of the visible text
The model answers with an element number ("click 7"), and we act on that element.
This is the same idea as the accessibility-tree mode of larger browser agents.
"""
import os
import re

from playwright.sync_api import Error as PWError
from playwright.sync_api import sync_playwright

MAX_ELEMENTS = 40
MAX_TEXT_CHARS = 1200

# Injected JS: tag EVERY visible interactive element with data-agent-id and describe it.
# Python then decides which ones to show the model (see _select).
_SCAN = r"""
() => {
  document.querySelectorAll('[data-agent-id]').forEach(e => e.removeAttribute('data-agent-id'));
  const sel = 'a[href], button, input:not([type=hidden]), select, textarea, [role=button], [role=link], summary';
  const out = []; const seen = new Set();
  for (const el of document.querySelectorAll(sel)) {
    const r = el.getBoundingClientRect(), st = getComputedStyle(el);
    if (r.width < 2 || r.height < 2 || st.visibility === 'hidden' || st.display === 'none') continue;
    const text = (el.innerText || '').trim(), title = (el.getAttribute('title') || '').trim();
    const cut = /(\.\.\.|…)$/.test(text);              // "A Light in the Att..." -> use full title
    let label = ((title && (cut || title.length > text.length)) ? title : text) || el.getAttribute('aria-label') ||
                el.getAttribute('placeholder') || el.value || el.getAttribute('alt') || '';
    label = label.replace(/\s+/g, ' ').trim().slice(0, 80);
    const tag = el.tagName.toLowerCase();
    const kind = tag === 'a' ? 'link' : tag === 'input' ? `input[${el.type}]` : tag;
    if (!label && !kind.startsWith('input') && tag !== 'textarea') continue;
    const key = kind + '|' + label;
    const isField = kind.startsWith('input') || tag === 'textarea' || tag === 'select';
    if (!isField && seen.has(key)) continue;    // skip repeats: 20x "Add to basket", footer menus...
    seen.add(key);
    const id = out.length + 1;
    el.setAttribute('data-agent-id', id);
    if (tag === 'a') el.removeAttribute('target');   // keep the agent in ONE tab
    out.push({id, kind, label,
              chrome: !!el.closest('nav, header, footer, aside, [role=navigation], .side_categories, .breadcrumb'),
              below: r.bottom >= 0});           // at or below the current scroll position
    if (out.length >= 600) break;
  }
  return out;
}
"""

# Main-content text: prefer <main>/<article>, fall back to body.
_TEXT = r"""
() => {
  const c = [...document.querySelectorAll('main, article, [role=main], #content, .content, .page_inner')]
            .sort((a, b) => b.innerText.length - a.innerText.length)[0];
  return (c && c.innerText.length > 200 ? c : document.body).innerText;
}
"""

_STOP = set("""a an the of to in on for and or is are be by with find open go show tell me my
what which who how page book books its it this that from get""".split())


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP and len(w) > 1}


def _select(elements: list[dict], goal: str, limit: int = MAX_ELEMENTS) -> list[dict]:
    """Choose which elements the model sees. Order of priority:
    1. elements whose label shares words with the goal   (the thing we're looking for)
    2. main-content elements at/below the scroll position (what's on screen now)
    3. input boxes                                       (search is often the shortcut)
    4. navigation/menu/footer links                      (least useful, often 50+ of them)"""
    gw = _words(goal)
    if re.search(r"\b(page|next)\b", goal, re.I):     # "page 2" / "next page" -> the pager link
        gw |= {"next", "»", "›"}

    def overlap(e):
        lw = _words(e["label"]) | ({e["label"].strip().lower()} if e["label"].strip() in "»›" else set())
        return len(gw & lw) / max(1, len(lw)) if gw and lw else 0.0

    matches = sorted((e for e in elements if overlap(e) > 0), key=overlap, reverse=True)[:15]
    content = [e for e in elements if not e["chrome"] and e["below"]]
    inputs = [e for e in elements if e["kind"].startswith(("input", "textarea", "select"))]
    chrome = [e for e in elements if e["chrome"]]
    chosen, ids = [], set()
    for group in (matches, content, inputs, chrome):
        for e in group:
            if len(chosen) >= limit:
                break
            if e["id"] not in ids:
                chosen.append(e)
                ids.add(e["id"])
    return sorted(chosen, key=lambda e: e["id"])     # back to page order for readability


def _relevant_lines(raw_text: str, goal: str, k: int = 6) -> list[str]:
    """Lines of page text that share words with the goal — so a small model doesn't have to
    dig '£47.82' out of 1,200 characters of text."""
    gw = _words(goal)
    if not gw:
        return []
    scored, seen = [], set()
    for line in raw_text.splitlines():
        line = " ".join(line.split())
        if not (3 <= len(line) <= 200) or line in seen:
            continue
        seen.add(line)
        hits = len(gw & _words(line))
        if hits:
            scored.append((hits, len(scored), line))
    best = sorted(scored, key=lambda x: (-x[0], x[1]))[:k]
    return [l for _, _, l in sorted(best, key=lambda x: x[1])]     # keep page order


class Browser:
    def __init__(self, headless: bool = False, slow_mo: int = 300):
        # channel: use a browser that's already installed (Edge on Windows) so nothing
        # extra has to be downloaded. Override with BROWSER_CHANNEL=chrome / chromium.
        channel = os.getenv("BROWSER_CHANNEL", "msedge")
        self._pw = sync_playwright().start()
        launch = dict(headless=headless, slow_mo=slow_mo)
        self._browser = (self._pw.chromium.launch(**launch) if channel == "chromium"
                         else self._pw.chromium.launch(channel=channel, **launch))
        self.page = self._browser.new_page(viewport={"width": 1280, "height": 900})
        self.elements: list[dict] = []
        self.start_url = ""          # set by the agent; goto() is locked to this site

    # ---------------------------------------------------------------- observe
    def observe(self, goal: str = "") -> str:
        try:
            self.page.wait_for_load_state("domcontentloaded", timeout=10_000)
        except PWError:
            pass
        all_elements = self.page.evaluate(_SCAN)
        self.elements = _select(all_elements, goal)
        raw = self.page.evaluate(_TEXT)
        text = " ".join(raw.split())[:MAX_TEXT_CHARS]
        relevant = _relevant_lines(raw, goal)
        lines = [f"URL: {self.page.url}", f"TITLE: {self.page.title()}", ""]
        if relevant:
            lines += ["RELEVANT LINES (page text matching the goal):"] + [f"  - {l}" for l in relevant] + [""]
        lines += [f"ELEMENTS ({len(self.elements)} of {len(all_elements)} shown):"]
        lines += [f"[{e['id']}] {e['kind']}: {e['label']}" + ("  (menu)" if e["chrome"] else "")
                  for e in self.elements]
        lines += ["", f"PAGE TEXT (start): {text}"]
        return "\n".join(lines)

    # ---------------------------------------------------------------- act
    def _el(self, id_: int):
        if not any(e["id"] == id_ for e in self.elements):
            raise ValueError(f"there is no element [{id_}] on this page")
        return self.page.locator(f'[data-agent-id="{id_}"]').first

    def click(self, id_: int):
        el = self._el(id_)
        try:
            el.click(timeout=5_000)
        except PWError as e:
            raise ValueError(f"could not click [{id_}]: {str(e).splitlines()[0]}")
        try:   # if the click navigated, wait for the new page; if not, this returns quickly
            self.page.wait_for_load_state("domcontentloaded", timeout=8_000)
        except PWError:
            pass

    def type(self, id_: int, text: str, submit: bool = True):
        el = self._el(id_)
        el.fill(text, timeout=5_000)
        if submit:
            el.press("Enter")
            try:
                self.page.wait_for_load_state("domcontentloaded", timeout=8_000)
            except PWError:
                pass

    def goto(self, url: str):
        if not url.startswith("http"):
            url = "https://" + url
        resp = self.page.goto(url, wait_until="domcontentloaded", timeout=20_000)
        if resp is not None and resp.status >= 400:
            raise ValueError(f"page not found (HTTP {resp.status}) at {url} — "
                             "do not guess URLs; click links or use the site's own search box")

    def back(self):
        self.page.go_back(wait_until="domcontentloaded", timeout=10_000)

    def scroll(self):
        before = self.page.evaluate("window.scrollY")
        self.page.mouse.wheel(0, 800)
        self.page.wait_for_timeout(300)
        if self.page.evaluate("window.scrollY") == before:
            raise ValueError("already at the bottom of the page — there is nothing more to see. "
                             "If the answer is in RELEVANT LINES or PAGE TEXT, reply done")

    def close(self):
        try:
            self._browser.close()
        finally:
            self._pw.stop()
