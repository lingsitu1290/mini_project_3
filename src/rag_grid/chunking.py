"""Chunking strategies.

Four strategies make up the chunking axis of the grid. Every chunk carries its
character span in the source document, which is what makes chunk-level
provenance (and any later span-anchored evaluation) possible.

Sizes are in CHARACTERS throughout, matching the reference implementation's
"256 chars, 50 overlap".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np

from .config import ChunkingConfig

TABLE_LINE_RE = re.compile(r"^\s*\|")            # applied per line (.match)
TABLE_ANYWHERE_RE = re.compile(r"^\s*\|", re.M)  # applied to whole documents
TABLE_SEP_RE = re.compile(r"^\s*\|[\s:|-]+\|\s*$")
NUMBER_RE = re.compile(r"\d[\d,.]*")
# SEC/annual-report boilerplate that generates worthless QA pairs.
BOILERPLATE_MARKERS = (
    "indicate by check mark",
    "securities registered pursuant",
    "commission file number",
    "incorporated by reference",
    "table of contents",
)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    start_char: int
    end_char: int
    index: int
    content_type: str = "prose"   # prose | table | mixed
    company_name: str = ""
    major_industry: str = ""

    @property
    def is_boilerplate(self) -> bool:
        low = self.text.lower()
        if any(m in low for m in BOILERPLATE_MARKERS):
            return True
        # The low-alpha test catches cover pages, checkbox blocks and rule
        # lines -- but financial tables are *legitimately* mostly digits and
        # pipes. Applying it to tables would exclude exactly the content whose
        # retrieval we most want to measure, so tables are exempt.
        if self.content_type == "table":
            return False
        letters = sum(1 for c in self.text if c.isalpha())
        non_space = sum(1 for c in self.text if not c.isspace())
        return non_space > 0 and letters / non_space < 0.4


def has_markdown_tables(text: str) -> bool:
    return bool(TABLE_ANYWHERE_RE.search(text))


def classify_content(text: str) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "prose"
    table_lines = sum(1 for ln in lines if TABLE_LINE_RE.match(ln))
    if table_lines == 0:
        # Raw PDF text has no pipes; treat numeric-dense blocks as tabular.
        numeric_lines = sum(
            1 for ln in lines if len(NUMBER_RE.findall(ln)) >= 3
        )
        frac = numeric_lines / len(lines)
    else:
        frac = table_lines / len(lines)
    if frac >= 0.6:
        return "table"
    if frac >= 0.2:
        return "mixed"
    return "prose"


def _make_chunk(doc, text: str, start: int, index: int, strategy: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc.sha1}:{strategy}:{index:06d}",
        doc_id=doc.sha1,
        text=text,
        start_char=start,
        end_char=start + len(text),
        index=index,
        content_type=classify_content(text),
        company_name=doc.company_name,
        major_industry=doc.major_industry,
    )


# --------------------------------------------------------------------------
# fixed_size
# --------------------------------------------------------------------------

def chunk_fixed_size(doc, text: str, cfg: ChunkingConfig) -> list[Chunk]:
    chunks: list[Chunk] = []
    stride = cfg.stride
    idx = 0
    for start in range(0, len(text), stride):
        window = text[start : start + cfg.chunk_size]
        if not window.strip():
            continue
        chunks.append(_make_chunk(doc, window, start, idx, cfg.name))
        idx += 1
        if start + cfg.chunk_size >= len(text):
            break
    return chunks


# --------------------------------------------------------------------------
# sentence
# --------------------------------------------------------------------------

_PUNKT_READY = False


def _ensure_punkt() -> None:
    global _PUNKT_READY
    if _PUNKT_READY:
        return
    import nltk

    for pkg in ("punkt_tab", "punkt"):
        try:
            nltk.data.find(f"tokenizers/{pkg}")
            _PUNKT_READY = True
            return
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
                nltk.data.find(f"tokenizers/{pkg}")
                _PUNKT_READY = True
                return
            except Exception:
                continue
    raise RuntimeError(
        "NLTK punkt tokenizer unavailable. Run: "
        "python -c \"import nltk; nltk.download('punkt_tab')\""
    )


def split_sentences(text: str) -> list[tuple[str, int]]:
    """Sentence-split, returning (sentence, start_char) pairs.

    Table rows are not sentences, so lines that look tabular are emitted whole
    rather than handed to the sentence tokenizer, which would shred them at
    every period inside a number.
    """
    _ensure_punkt()
    from nltk.tokenize import sent_tokenize

    out: list[tuple[str, int]] = []
    pos = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if not stripped:
            pos += len(line)
            continue
        if TABLE_LINE_RE.match(line) or len(NUMBER_RE.findall(line)) >= 3:
            out.append((stripped, pos))
        else:
            cursor = 0
            for sent in sent_tokenize(stripped):
                found = line.find(sent, cursor)
                if found < 0:
                    found = cursor
                out.append((sent, pos + found))
                cursor = found + len(sent)
        pos += len(line)
    return out


def chunk_sentence(doc, text: str, cfg: ChunkingConfig) -> list[Chunk]:
    sents = split_sentences(text)
    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_start = 0
    size = 0
    idx = 0

    for sent, start in sents:
        if buf and size + len(sent) + 1 > cfg.chunk_size:
            body = " ".join(buf)
            chunks.append(_make_chunk(doc, body, buf_start, idx, cfg.name))
            idx += 1
            buf, size = [], 0
        if not buf:
            buf_start = start
        buf.append(sent)
        size += len(sent) + 1

    if buf:
        chunks.append(_make_chunk(doc, " ".join(buf), buf_start, idx, cfg.name))
    return chunks


# --------------------------------------------------------------------------
# semantic
# --------------------------------------------------------------------------

EmbedFn = Callable[[Sequence[str]], np.ndarray]


def chunk_semantic(
    doc, text: str, cfg: ChunkingConfig, embed: EmbedFn
) -> list[Chunk]:
    """Split where consecutive-sentence embedding distance spikes.

    The boundary-detection model is pinned (config.SEMANTIC_BOUNDARY_MODEL) so
    the chunking axis stays independent of the embedding axis of the grid.
    """
    sents = split_sentences(text)
    if len(sents) < 3:
        return chunk_sentence(doc, text, cfg)

    texts = [s for s, _ in sents]
    vecs = embed(texts)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = vecs / norms
    # cosine distance between neighbours
    sims = np.sum(unit[:-1] * unit[1:], axis=1)
    dists = 1.0 - sims
    threshold = float(np.percentile(dists, cfg.breakpoint_percentile))

    chunks: list[Chunk] = []
    buf: list[str] = [texts[0]]
    buf_start = sents[0][1]
    idx = 0
    for i in range(1, len(texts)):
        too_big = sum(len(b) + 1 for b in buf) + len(texts[i]) > cfg.chunk_size
        if dists[i - 1] >= threshold or too_big:
            chunks.append(
                _make_chunk(doc, " ".join(buf), buf_start, idx, cfg.name)
            )
            idx += 1
            buf, buf_start = [], sents[i][1]
        buf.append(texts[i])
    if buf:
        chunks.append(_make_chunk(doc, " ".join(buf), buf_start, idx, cfg.name))
    return chunks


# --------------------------------------------------------------------------
# table_aware
# --------------------------------------------------------------------------

def chunk_table_aware(doc, text: str, cfg: ChunkingConfig) -> list[Chunk]:
    """Keep markdown tables intact; repeat the header row when splitting one.

    Fixed-size splitting orphans table headers, so a retrieved chunk reads
    `| 1,234 | 5,678 |` with no column labels or fiscal years -- retrieval
    scores a hit while the number is unusable. This strategy makes that
    failure mode visible by removing it.
    """
    if not has_markdown_tables(text):
        # Nothing to preserve: fall back to sentence chunking for this
        # document. The caller is responsible for detecting the case where NO
        # document has tables, which means the strategy is silently a
        # duplicate of sentence_512 rather than a comparison (raw PDF parsers
        # emit no pipes, so this strategy needs parser="docling").
        sub = ChunkingConfig(
            name=cfg.name, strategy="sentence",
            chunk_size=cfg.chunk_size, overlap=0,
        )
        return chunk_sentence(doc, text, sub)

    lines = text.splitlines(keepends=True)
    blocks: list[tuple[str, int, bool]] = []  # (text, start, is_table)
    buf: list[str] = []
    buf_start = 0
    pos = 0
    in_table = False

    def flush():
        if buf:
            blocks.append(("".join(buf), buf_start, in_table))

    for line in lines:
        is_tbl = bool(TABLE_LINE_RE.match(line))
        if is_tbl != in_table:
            flush()
            buf, buf_start, in_table = [], pos, is_tbl
        buf.append(line)
        pos += len(line)
    flush()

    chunks: list[Chunk] = []
    idx = 0
    for block_text, block_start, is_tbl in blocks:
        if not block_text.strip():
            continue
        if not is_tbl:
            sub = ChunkingConfig(
                name=cfg.name, strategy="sentence", chunk_size=cfg.chunk_size,
                overlap=0,
            )
            for c in chunk_sentence(doc, block_text, sub):
                c.chunk_id = f"{doc.sha1}:{cfg.name}:{idx:06d}"
                c.start_char += block_start
                c.end_char += block_start
                c.index = idx
                chunks.append(c)
                idx += 1
            continue

        if len(block_text) <= cfg.chunk_size:
            chunks.append(_make_chunk(doc, block_text, block_start, idx, cfg.name))
            idx += 1
            continue

        rows = block_text.splitlines(keepends=True)
        header = [r for r in rows[:2]]          # header + separator row
        header_text = "".join(header)
        body = rows[len(header):]
        buf_rows: list[str] = []
        size = len(header_text)
        for row in body:
            if buf_rows and size + len(row) > cfg.chunk_size:
                chunks.append(
                    _make_chunk(doc, header_text + "".join(buf_rows),
                                block_start, idx, cfg.name)
                )
                idx += 1
                buf_rows, size = [], len(header_text)
            buf_rows.append(row)
            size += len(row)
        if buf_rows:
            chunks.append(
                _make_chunk(doc, header_text + "".join(buf_rows),
                            block_start, idx, cfg.name)
            )
            idx += 1
    return chunks


# --------------------------------------------------------------------------
# dispatch
# --------------------------------------------------------------------------

def chunk_document(
    doc, text: str, cfg: ChunkingConfig, embed: EmbedFn | None = None
) -> list[Chunk]:
    if cfg.strategy == "fixed_size":
        return chunk_fixed_size(doc, text, cfg)
    if cfg.strategy == "sentence":
        return chunk_sentence(doc, text, cfg)
    if cfg.strategy == "table_aware":
        return chunk_table_aware(doc, text, cfg)
    if cfg.strategy == "semantic":
        if embed is None:
            raise ValueError("semantic chunking requires an embed function")
        return chunk_semantic(doc, text, cfg, embed)
    raise ValueError(f"unknown strategy: {cfg.strategy}")
