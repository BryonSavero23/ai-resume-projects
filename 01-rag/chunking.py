"""Step 2a — turn the Employment Act PDF into section-aware chunks.

Why not just cut every 500 words?  Legal text is organised by *section*
("37. Length of eligible period..."). A fixed-size cut can split one rule
across two chunks, or glue two unrelated rules together — and then
retrieval returns half an answer. So we:

  1. extract text page by page, dropping page headers/footers
  2. split on section boundaries  ->  one chunk per section
  3. split sections that are too long into overlapping pieces
  4. prefix every chunk with its PART + section title, so each chunk
     makes sense on its own (this also helps the embedding!)
"""
import re
from dataclasses import dataclass, asdict
from pypdf import PdfReader

MAX_WORDS = 350      # long sections get split into pieces about this size
OVERLAP_WORDS = 50   # ...with this much overlap so no sentence is orphaned

# "Employment   45"  /  "46   Laws of Malaysia   ACT 265"  /  bare page numbers
_PAGE_HEADER = re.compile(r"^\s*(Employment\s+\d+|\d+\s+Laws of Malaysia.*|\d+)\s*$")
# A section title line, then the section number: "Maternity leave\n\n37. (1) ..."
_SECTION = re.compile(
    # title = 1-3 lines right after a blank line, none ending in . ; : (those would be
    # the tail of the previous section), immediately followed by "37. "
    r"(?:^|\n\n)(?P<title>[A-Z(][^\n]{2,160}(?<![.;:])(?:\n[^\n]{1,160}(?<![.;:])){0,2})\n\n?(?P<num>\d{1,3}[A-Z]{0,2})\.\s",
)
_PART = re.compile(r"^PART\s+([IVXL]+[A-Z]?)\s*\n\s*([A-Z ,’'\-—]+(?:\n[A-Z ,’'\-—]+)?)$", re.M)
_SCHEDULE = re.compile(r"^\s*((?:FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH) SCHEDULE)\s*$", re.M)


@dataclass
class Chunk:
    id: str          # e.g. "s37-1"
    section: str     # e.g. "37"
    title: str       # e.g. "Length of eligible period and entitlement to maternity allowance"
    part: str        # e.g. "PART IX — PREGNANCY AND MATERNITY"
    page: int        # 1-based page where the section starts
    text: str        # what gets embedded and shown to the LLM

    def to_dict(self):
        return asdict(self)


def load_body(pdf_path: str) -> tuple[str, list[int]]:
    """Return (clean body text, list of char offsets where each page starts)."""
    pages = [p.extract_text() or "" for p in PdfReader(pdf_path).pages]
    # Skip cover + table of contents: the body starts at the page with "1. (1)"
    start = next(i for i, p in enumerate(pages) if re.search(r"^\s*1\.\s+\(1\)", p, re.M))
    text, page_starts = "", []
    for i in range(start, len(pages)):
        lines = [l.rstrip() for l in pages[i].split("\n")]
        lines = [l for l in lines[:4] if not _PAGE_HEADER.match(l)] + lines[4:]
        page_starts.append((len(text), i + 1))
        text += "\n".join(l.strip() for l in lines) + "\n"
    text = re.sub(r"\n{3,}", "\n\n", text)  # collapse blank runs
    return text, page_starts


def _page_at(offset: int, page_starts) -> int:
    page = page_starts[0][1]
    for off, p in page_starts:
        if off > offset:
            break
        page = p
    return page


def _split_long(words: list[str]) -> list[str]:
    if len(words) <= MAX_WORDS:
        return [" ".join(words)]
    step = MAX_WORDS - OVERLAP_WORDS
    return [" ".join(words[i:i + MAX_WORDS]) for i in range(0, len(words) - OVERLAP_WORDS, step)]


def chunk_pdf(pdf_path: str) -> list[Chunk]:
    text, page_starts = load_body(pdf_path)

    # Where each section / schedule starts
    schedules = [(m.start(), m.group(1).title(), m.group(1).title()) for m in _SCHEDULE.finditer(text)]
    first_schedule = schedules[0][0] if schedules else len(text)
    # numbered items inside the Schedules ("1. Any person...") are NOT sections
    marks = [(m.start("title"), m.group("num"), " ".join(m.group("title").split()))
             for m in _SECTION.finditer(text) if m.start() < first_schedule]
    marks += [m for m in schedules if m[1] == "First Schedule"]  # 2nd = list of repealed 1950s laws
    marks.sort()
    parts = [(m.start(), f"PART {m.group(1)} — {' '.join(m.group(2).split())}") for m in _PART.finditer(text)]

    chunks: list[Chunk] = []
    for i, (start, num, title) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        body = text[start:end]
        # drop the title lines themselves (we add the title back as a clean header)
        if num[0].isdigit():
            body = body[body.find(f"{num}. "):]
        # strip "9. (Deleted by ...)." stubs of repealed sections that trail this one
        body = re.sub(r"(\s*\d{1,3}[A-Z]{0,2}\.\s+\((?:Deleted|Omitted)[^)]*\)\.?)+\s*$", "", body)
        words = body.split()
        if len(words) < 5 or re.match(r"\S+\s+\((Deleted|Omitted)", body):
            continue         # repealed sections have no content
        part = next((p for off, p in reversed(parts) if off <= start), "")
        label = f"Section {num}" if num[0].isdigit() else num
        header = f"Employment Act 1955 — {part}\n{label}: {title}\n"
        for j, piece in enumerate(_split_long(words), 1):
            chunks.append(Chunk(
                id=f"s{num}-{j}" if num[0].isdigit() else f"{num.split()[0].lower()}-sched-{j}",
                section=num, title=title, part=part,
                page=_page_at(start, page_starts), text=header + piece,
            ))
    return chunks


if __name__ == "__main__":
    import sys, statistics
    from pathlib import Path
    default_pdf = Path(__file__).parent / "data" / "Akta Kerja 1955 (Akta 265)_0.pdf"
    chunks = chunk_pdf(sys.argv[1] if len(sys.argv) > 1 else str(default_pdf))
    sizes = [len(c.text.split()) for c in chunks]
    print(f"{len(chunks)} chunks from {len({c.section for c in chunks})} sections | "
          f"words/chunk: median {statistics.median(sizes):.0f}, max {max(sizes)}")
    for c in chunks:
        if c.section == "37":
            print("\n--- example chunk", c.id, "page", c.page, "---\n" + c.text[:700], "...")
            break
