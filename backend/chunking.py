# backend/chunking.py - structure-aware chunking with page numbers
"""
Fixed-size chunks cut through sections and forget where they came from.
Here a document is split into sections at its headings, each section is
chunked on its own (so a chunk never mixes two sections), and every chunk
records:

  - its pages (page_start/page_end, PDFs only), for citations
  - its section heading, prefixed to the chunk text together with the
    document title, e.g. "crestor-rosuvastatin-fda-2026 | 2.2 Dosage ..."

The prefix matters: a chunk that only says "do not exceed 10 mg" does not
say which drug. With the title in the text, the embedding, the reranker
and the LLM all see it.
"""
import bisect
import re

# Bump when chunking changes: startup re-indexes documents chunked by an
# older version, even if their text did not change.
CHUNKER_VERSION = 3

MIN_SECTION_CHARS = 300   # shorter sections are merged into the next one

_NUMBERED = re.compile(r"^\d{1,2}(\.\d{1,2}){0,3}\.?\s+[A-Z][^.]{2,}$")   # "2.2 Dosage in Renal ..."
_MARKDOWN = re.compile(r"^#{1,6}\s+\S")


def clean_heading(line: str) -> str:
    """'---- WARNINGS ----' -> 'WARNINGS'; '2.7 Funding  6' (table of contents) -> '2.7 Funding'."""
    line = line.strip().lstrip("#").strip(" -=_*	")
    return re.sub(r"\s{2,}\d{1,4}$", "", line).strip()


def is_heading(line: str) -> bool:
    if _MARKDOWN.match(line.strip()):
        return True
    line = clean_heading(line)
    if not line or len(line) > 90 or line.endswith((".", ",", ";", ":")):
        return False
    if _NUMBERED.match(line):
        return True
    letters = [c for c in line if c.isalpha()]
    words = line.split()
    # "WARNINGS AND PRECAUTIONS": all caps, a few words, mostly letters. Codes such
    # as "UPJ:LPTR:R2" (label ids) are all caps too, but full of symbols and digits.
    visible = [c for c in line if not c.isspace()]
    mostly_letters = len(letters) >= 0.85 * len(visible)
    return len(letters) >= 6 and mostly_letters and all(c.isupper() for c in letters) and 1 <= len(words) <= 8


def chunk_spans(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[tuple[int, int]]:
    """(start, end) offsets of overlapping chunks, ending at a sentence when possible."""
    spans, start = [], 0
    chunk_overlap = min(chunk_overlap, chunk_size // 2)
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            for sep in (". ", "! ", "? ", "\n"):
                pos = text.rfind(sep, end - 150, end)
                if pos > start:
                    end = pos + len(sep)
                    break
        else:
            end = len(text)
        if text[start:end].strip():
            spans.append((start, end))
        if end >= len(text):
            break
        start = max(end - chunk_overlap, start + 1)
        # Begin the overlap at a word, not in the middle of one.
        space = text.find(" ", start, end)
        if 0 <= space < end - 1:
            start = space + 1
    return spans


def split_sections(text: str) -> list[tuple[int, int, str]]:
    """(start, end, heading) for each section; heading '' before the first one."""
    sections, start, heading, pos = [], 0, "", 0
    for line in text.splitlines(keepends=True):
        if is_heading(line) and pos > start:
            if pos - start >= MIN_SECTION_CHARS:
                sections.append((start, pos, heading))
                start = pos
            heading = clean_heading(line)
        elif is_heading(line):
            heading = clean_heading(line)
        pos += len(line)
    if pos > start:
        sections.append((start, pos, heading))
    return sections


def chunk_document(pages: list[str], title: str, chunk_size: int = 1000,
                   chunk_overlap: int = 200) -> list[dict]:
    """Chunk a document given as a list of page texts (one item if it has no pages).
    Returns [{"text", "section", "page_start", "page_end"}]; pages are 1-based,
    None when the document has no pages."""
    full, page_offsets = "", []
    for p in pages:
        page_offsets.append(len(full))
        full += p.rstrip() + "\n"
    has_pages = len(pages) > 1

    def page_at(offset: int) -> int | None:
        return bisect.bisect_right(page_offsets, offset) if has_pages else None

    chunks = []
    for s_start, s_end, heading in split_sections(full):
        section = full[s_start:s_end]
        for c_start, c_end in chunk_spans(section, chunk_size, chunk_overlap):
            body = section[c_start:c_end].strip()
            label = f"{title} | {heading}" if heading else title
            chunks.append({
                "text": f"[{label}]\n{body}",
                "section": heading,
                "page_start": page_at(s_start + c_start),
                "page_end": page_at(s_start + c_end - 1),
            })
    return chunks
