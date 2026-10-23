"""PDF extraction with multiple libraries, plus output-quality comparison.

The dataset ships Docling markdown conversions alongside the PDFs, which gives
us a strong silver-standard reference to score the three required libraries
against. These are native-text PDFs (checkbox glyphs survive conversion
intact), so this is a layout/extraction comparison, not an OCR bake-off.

Quality metric choice matters on this corpus: 58% of the real questions are
numeric and the answers live in 123k markdown table rows. A parser that
recovers prose beautifully but mangles digits is useless here, so
`numeric_recall` is the headline metric rather than character overlap.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import CACHE_DIR, ParserName

NUMBER_RE = re.compile(r"\d[\d,.]*")
WORD_RE = re.compile(r"[A-Za-z]{2,}")
# Docling marks page boundaries as {N}----------
PAGE_MARKER_RE = re.compile(r"^\{(\d+)\}-+$", re.M)


@dataclass
class ParseResult:
    parser: ParserName
    doc_id: str
    text: str
    seconds: float
    n_pages: int = 0
    error: str | None = None


@dataclass
class ParserQuality:
    parser: ParserName
    doc_id: str
    seconds: float
    n_chars: int
    numeric_recall: float          # vs Docling reference
    table_row_recall: float        # pipe-rows recovered vs reference
    alpha_ratio: float             # letters / non-space chars
    word_validity: float           # share of alpha tokens that look like words
    broken_word_rate: float        # hyphen-newline artifacts per 1k words
    error: str | None = None


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------

def parse_pymupdf(path: Path) -> tuple[str, int]:
    import pymupdf

    parts: list[str] = []
    with pymupdf.open(path) as doc:
        n = doc.page_count
        for page in doc:
            parts.append(page.get_text("text"))
    return "\n".join(parts), n


def parse_pypdf(path: Path) -> tuple[str, int]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    parts = [(p.extract_text() or "") for p in reader.pages]
    return "\n".join(parts), len(reader.pages)


def parse_pdfplumber(path: Path) -> tuple[str, int]:
    import pdfplumber

    parts: list[str] = []
    with pdfplumber.open(path) as pdf:
        n = len(pdf.pages)
        for page in pdf.pages:
            parts.append(page.extract_text() or "")
    return "\n".join(parts), n


def parse_docling(path: Path) -> tuple[str, int]:
    """Read the bundled Docling markdown conversion (the reference parse)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    return text, len(PAGE_MARKER_RE.findall(text))


PARSERS = {
    "pymupdf": parse_pymupdf,
    "pypdf": parse_pypdf,
    "pdfplumber": parse_pdfplumber,
}


def parse_document(doc, parser: ParserName, use_cache: bool = True) -> ParseResult:
    """Parse one document with the named parser, caching the text to disk.

    pdfplumber runs ~0.5-2 s/page and these documents are a median 125 pages,
    so caching is not optional if you intend to iterate.
    """
    cache_path = CACHE_DIR / "parsed" / parser / f"{doc.sha1}.txt"
    if use_cache and cache_path.exists():
        text = cache_path.read_text(encoding="utf-8", errors="replace")
        return ParseResult(parser, doc.sha1, text, 0.0, n_pages=0)

    start = time.perf_counter()
    try:
        if parser == "docling":
            text, n_pages = parse_docling(doc.markdown_path)
        else:
            text, n_pages = PARSERS[parser](doc.pdf_path)
    except Exception as exc:  # a parser failing on a document is a finding
        return ParseResult(parser, doc.sha1, "", time.perf_counter() - start,
                           error=f"{type(exc).__name__}: {exc}")
    elapsed = time.perf_counter() - start

    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(text, encoding="utf-8")
    return ParseResult(parser, doc.sha1, text, elapsed, n_pages=n_pages)


# --------------------------------------------------------------------------
# Quality scoring against the Docling reference
# --------------------------------------------------------------------------

def _numbers(text: str) -> set[str]:
    # Normalise thousands separators so 1,234 and 1234 compare equal.
    return {m.group(0).replace(",", "").rstrip(".") for m in NUMBER_RE.finditer(text)}


def _word_validity(text: str) -> float:
    """Share of alphabetic tokens that have a plausible vowel/consonant mix.

    Encoding damage and column bleed produce tokens like 'thesharesofthe' or
    'cid:12'; a cheap vowel-presence test catches most of it without needing a
    dictionary.
    """
    words = WORD_RE.findall(text)
    if not words:
        return 0.0
    ok = sum(1 for w in words if re.search(r"[aeiouAEIOU]", w) and len(w) <= 30)
    return ok / len(words)


def score_parse(result: ParseResult, reference_text: str) -> ParserQuality:
    text = result.text
    if result.error or not text.strip():
        return ParserQuality(result.parser, result.doc_id, result.seconds,
                             0, 0.0, 0.0, 0.0, 0.0, 0.0, error=result.error)

    ref_nums = _numbers(reference_text)
    got_nums = _numbers(text)
    numeric_recall = len(ref_nums & got_nums) / len(ref_nums) if ref_nums else 0.0

    ref_rows = len(re.findall(r"^\|", reference_text, re.M))
    # Raw PDF parsers emit no markdown pipes, so count visually tabular lines:
    # lines holding 3+ numeric groups separated by whitespace runs.
    got_rows = len(
        [ln for ln in text.splitlines() if len(NUMBER_RE.findall(ln)) >= 3]
    )
    table_row_recall = min(got_rows / ref_rows, 1.0) if ref_rows else 0.0

    non_space = [c for c in text if not c.isspace()]
    alpha_ratio = (
        sum(1 for c in non_space if c.isalpha()) / len(non_space)
        if non_space else 0.0
    )

    words = WORD_RE.findall(text)
    broken = len(re.findall(r"-\s*\n\s*[a-z]", text))
    broken_rate = (broken / len(words) * 1000) if words else 0.0

    return ParserQuality(
        parser=result.parser,
        doc_id=result.doc_id,
        seconds=result.seconds,
        n_chars=len(text),
        numeric_recall=numeric_recall,
        table_row_recall=table_row_recall,
        alpha_ratio=alpha_ratio,
        word_validity=_word_validity(text),
        broken_word_rate=broken_rate,
    )


def aggregate_quality(rows: list[ParserQuality]) -> dict[str, dict[str, float]]:
    """Mean each quality metric per parser."""
    by_parser: dict[str, list[ParserQuality]] = {}
    for r in rows:
        by_parser.setdefault(r.parser, []).append(r)

    out: dict[str, dict[str, float]] = {}
    for parser, items in by_parser.items():
        ok = [i for i in items if i.error is None]
        n = len(ok) or 1
        out[parser] = {
            "docs_ok": float(len(ok)),
            "docs_failed": float(len(items) - len(ok)),
            "seconds_per_doc": sum(i.seconds for i in ok) / n,
            "chars_per_doc": sum(i.n_chars for i in ok) / n,
            "numeric_recall": sum(i.numeric_recall for i in ok) / n,
            "table_row_recall": sum(i.table_row_recall for i in ok) / n,
            "alpha_ratio": sum(i.alpha_ratio for i in ok) / n,
            "word_validity": sum(i.word_validity for i in ok) / n,
            "broken_word_rate": sum(i.broken_word_rate for i in ok) / n,
        }
    return out
