"""Project 3 — the browser "body": turn a web page into text an LLM can act on.

A 3B model can't read screenshots, so each step we describe the page as:
  * URL + title
  * a NUMBERED list of the visible interactive elements (links, buttons, inputs)
  * the start of the visible text
The model answers with an element number ("click 7"), and we act on that element.
This is the same idea as the accessibility-tree mode of larger browser agents.
"""
import os

from playwright.sync_api import Error as PWError
from playwright.sync_api import sync_playwright

MAX_ELEMENTS = 50
MAX_TEXT_CHARS = 1200

# Injected JS: tag every visible interactive element with data-agent-id and describe it.
_SCAN = r"""
(maxN) => {
  document.querySelectorAll('[data-agent-id]').forEach(e => e.removeAttribute('data-agent-id'));
  const sel = 'a[href], button, input:not([type=hidden]), select, textarea, [role=button], [role=link], summary';
  const out = []; const seen = new Set();
  for (const el of document.querySelectorAll(sel)) {
    const r = el.getBoundingClientRect(), st = getComputedStyle(el);
    if (r.width < 2 || r.height < 2 || st.visibility === 'hidden' || st.display === 'none') continue;
    let label = (el.innerText || el.getAttribute('aria-label') || el.getAttribute('title') ||
                 el.getAttribute('placeholder') || el.value || el.getAttribute('alt') || '').trim();
    label = label.replace(/\s+/g, ' ').slice(0, 80);
    const tag = el.tagName.toLowerCase();
    const kind = tag === 'a' ? 'link' : tag === 'input' ? `input[${el.type}]` : tag;
    if (!label && !kind.startsWith('input') && tag !== 'textarea') continue;
    const key = kind + '|' + label;
    if (tag === 'a' && seen.has(key)) continue;   // skip duplicate links (menus repeated in footers)
    seen.add(key);
    const id = out.length + 1;
    el.setAttribute('data-agent-id', id);
    if (tag === 'a') el.removeAttribute('target');   // keep the agent in ONE tab
    out.push({id, kind, label});
    if (out.length >= maxN) break;
  }
  return out;
}
"""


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

    # ---------------------------------------------------------------- observe
    def observe(self) -> str:
        try:
            self.page.wait_for_load_state("domcontentloaded", timeout=10_000)
        except PWError:
            pass
        self.elements = self.page.evaluate(_SCAN, MAX_ELEMENTS)
        text = " ".join(self.page.inner_text("body").split())[:MAX_TEXT_CHARS]
        lines = [f"URL: {self.page.url}", f"TITLE: {self.page.title()}", "", "ELEMENTS:"]
        lines += [f"[{e['id']}] {e['kind']}: {e['label']}" for e in self.elements]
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
        self.page.goto(url, wait_until="domcontentloaded", timeout=20_000)

    def back(self):
        self.page.go_back(wait_until="domcontentloaded", timeout=10_000)

    def scroll(self):
        self.page.mouse.wheel(0, 800)

    def close(self):
        try:
            self._browser.close()
        finally:
            self._pw.stop()
