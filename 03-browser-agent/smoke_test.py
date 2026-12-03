"""Step 0 — can Python drive a browser on this machine? (no LLM involved)

    python 03-browser-agent/smoke_test.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
try:
    from browser import Browser
except ImportError:
    sys.exit("playwright is not installed:  python -m pip install playwright")

b = Browser(headless=False)
try:
    b.goto("https://books.toscrape.com")
    obs = b.observe("Find the price of the book Sharp Objects")
    print(obs[:1600])
    print(f"\n✅ Browser works: found {len(b.elements)} interactive elements.")
finally:
    b.close()
