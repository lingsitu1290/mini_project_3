"""LLM-powered synthetic QA generation, per chunking configuration.

One question set is generated per chunking config and shared across that
config's embedding models and retrieval methods. That is what makes the
embedding and retrieval axes of the grid fair comparisons: identical
questions, identical chunks, one variable moving.

Scope limitation worth stating plainly in any write-up: because each config's
questions are generated from its own chunks, the gold chunk is known by
construction -- which is why no annotation is needed -- but scores are NOT
comparable ACROSS chunking configs, since each is scored on a different
question set. Within a chunking config the comparisons are clean.

Generation guards that matter:
  * paraphrase away from source wording, or BM25 gets an unearned advantage
    over vector search purely from vocabulary overlap
  * reject questions not answerable from the chunk alone
  * skip boilerplate (SEC cover pages, checkbox blocks) which yields junk
  * stratify across prose/table/mixed so the table breakdown is populated
"""
from __future__ import annotations

import json
import os
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Sequence

from pydantic import BaseModel, Field

from .chunking import Chunk
from .config import CACHE_DIR, ChunkingConfig, RunConfig

NUMBER_RE = re.compile(r"\d[\d,.]*")


# --------------------------------------------------------------------------
# Structured output schema (Instructor)
# --------------------------------------------------------------------------

class GeneratedQA(BaseModel):
    """Schema Instructor coerces the LLM into."""

    question: str = Field(
        description=(
            "A specific, self-contained question answerable using ONLY the "
            "passage. Use different wording from the passage where possible; "
            "do not quote long spans verbatim. Never refer to 'the passage', "
            "'this chunk', or 'the text'."
        )
    )
    answer: str = Field(description="The concise answer, taken from the passage.")
    answerable_from_passage: bool = Field(
        description=(
            "True only if the passage alone fully contains the answer. "
            "False if answering needs surrounding context such as a table "
            "header, a fiscal year, or a company name that is absent."
        )
    )
    question_type: Literal["number", "boolean", "name", "other"] = Field(
        description="Expected answer shape."
    )


@dataclass
class QAPair:
    question_id: str
    question: str
    answer: str
    gold_chunk_id: str
    doc_id: str
    chunking_config: str
    content_type: str
    question_type: str

    def to_json(self) -> dict:
        return asdict(self)


SYSTEM_PROMPT = (
    "You write evaluation questions for a retrieval system over corporate "
    "annual reports. Given one passage, write a single question that a "
    "financial analyst might realistically ask, which the passage answers "
    "completely on its own.\n\n"
    "Rules:\n"
    "1. Paraphrase. Do not reuse distinctive phrases from the passage "
    "verbatim -- a question that copies the passage's wording tests keyword "
    "matching rather than retrieval.\n"
    "2. The question must stand alone. Never mention 'the passage', 'the "
    "text', 'this document', or 'the chunk'.\n"
    "3. If the passage is boilerplate, a fragment, or a table body with no "
    "headers, set answerable_from_passage to false.\n"
    "4. Prefer specifics (figures, names, dates) over generalities."
)


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------

def sample_chunks_for_qa(
    chunks: Sequence[Chunk], n: int, seed: int = 7, min_chars: int = 80
) -> list[Chunk]:
    """Stratified sample across content types, skipping junk.

    Over-samples relative to n because the answerability filter will reject
    some; callers trim to n after generation.
    """
    eligible = [
        c for c in chunks
        if len(c.text.strip()) >= min_chars and not c.is_boilerplate
    ]
    if not eligible:
        eligible = [c for c in chunks if len(c.text.strip()) >= min_chars]
    if not eligible:
        return []

    by_type: dict[str, list[Chunk]] = {}
    for c in eligible:
        by_type.setdefault(c.content_type, []).append(c)

    rng = random.Random(seed)
    for group in by_type.values():
        rng.shuffle(group)

    # Round-robin across content types for an even spread.
    order = sorted(by_type, key=lambda t: -len(by_type[t]))
    out: list[Chunk] = []
    i = 0
    while len(out) < n:
        progressed = False
        for t in order:
            if i < len(by_type[t]):
                out.append(by_type[t][i])
                progressed = True
                if len(out) == n:
                    break
        if not progressed:
            break
        i += 1
    return out


# --------------------------------------------------------------------------
# Offline mock generator
# --------------------------------------------------------------------------

def _mock_qa(chunk: Chunk) -> GeneratedQA | None:
    """Template question for offline wiring verification only.

    Deliberately crude. It does NOT paraphrase, so mock runs will show
    inflated BM25 performance -- which is itself a useful demonstration of the
    lexical-leakage effect the real generator's paraphrase rule guards against.
    """
    text = " ".join(chunk.text.split())
    if len(text) < 80:
        return None
    nums = NUMBER_RE.findall(text)
    if nums:
        target = max(nums, key=len)
        anchor = text[: text.find(target)][-90:].strip() or text[:90]
        return GeneratedQA(
            question=f"What figure is reported in connection with: {anchor}?",
            answer=target,
            answerable_from_passage=True,
            question_type="number",
        )
    return GeneratedQA(
        question=f"What does the report state regarding: {text[:110]}?",
        answer=text[:200],
        answerable_from_passage=True,
        question_type="other",
    )


# --------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------

class QAGenerator:
    def __init__(self, run: RunConfig, mock: bool = False):
        self.run = run
        self.mock = mock
        self._client = None
        self.llm_calls = 0
        self.rejected_unanswerable = 0
        self.rejected_error = 0

    @property
    def client(self):
        if self._client is None:
            import instructor
            from openai import OpenAI

            if self.run.qa_provider == "openrouter":
                key = os.environ.get("OPENROUTER_API_KEY")
                if not key:
                    raise RuntimeError("OPENROUTER_API_KEY is not set")
                base = OpenAI(
                    api_key=key, base_url="https://openrouter.ai/api/v1"
                )
            else:
                key = os.environ.get("OPENAI_API_KEY")
                if not key:
                    raise RuntimeError(
                        "OPENAI_API_KEY is not set. Run with --mock-qa to "
                        "verify the pipeline offline."
                    )
                base = OpenAI(api_key=key)
            self._client = instructor.from_openai(base)
        return self._client

    def _generate_one(self, chunk: Chunk) -> GeneratedQA | None:
        if self.mock:
            return _mock_qa(chunk)
        try:
            qa = self.client.chat.completions.create(
                model=self.run.qa_model,
                response_model=GeneratedQA,
                max_retries=2,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Company: {chunk.company_name}\n"
                            f"Industry: {chunk.major_industry}\n"
                            f"Passage:\n---\n{chunk.text}\n---"
                        ),
                    },
                ],
            )
            self.llm_calls += 1
            return qa
        except Exception as exc:
            self.rejected_error += 1
            print(f"  [warn] QA generation failed for {chunk.chunk_id}: {exc}")
            return None

    def generate(
        self, chunks: Sequence[Chunk], cfg: ChunkingConfig, n: int
    ) -> list[QAPair]:
        # Over-sample 1.6x to absorb answerability rejections.
        candidates = sample_chunks_for_qa(
            chunks, int(n * 1.6) + 5, seed=self.run.qa_seed
        )
        pairs: list[QAPair] = []
        for chunk in candidates:
            if len(pairs) >= n:
                break
            qa = self._generate_one(chunk)
            if qa is None:
                continue
            if not qa.answerable_from_passage:
                self.rejected_unanswerable += 1
                continue
            if not qa.question.strip():
                continue
            pairs.append(
                QAPair(
                    question_id=f"{cfg.name}:q{len(pairs):04d}",
                    question=qa.question.strip(),
                    answer=qa.answer.strip(),
                    gold_chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    chunking_config=cfg.name,
                    content_type=chunk.content_type,
                    question_type=qa.question_type,
                )
            )
        return pairs


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------

def qa_cache_path(
    cfg_name: str, parser: str, n_docs: int, mock: bool
) -> Path:
    """Cache path keyed by everything that changes the chunk set.

    Chunk ids are (doc, config_name, index), so two parsers produce COLLIDING
    ids over different text. Omitting the parser from this key silently serves
    QA whose gold ids point at the wrong content -- which shows up as a
    mysteriously collapsed MRR rather than an error.
    """
    suffix = "_mock" if mock else ""
    return CACHE_DIR / "qa" / f"{cfg_name}__{parser}__{n_docs}docs{suffix}.json"


def save_qa(pairs: Sequence[QAPair], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([p.to_json() for p in pairs], indent=2))


def load_qa(path: Path) -> list[QAPair]:
    return [QAPair(**d) for d in json.loads(path.read_text())]


def lexical_overlap_report(pairs: Sequence[QAPair],
                           chunks_by_id: dict[str, Chunk]) -> dict[str, float]:
    """Diagnostic: how much question vocabulary is copied from the gold chunk.

    High overlap means BM25 wins for the wrong reason. Report it alongside the
    retrieval results so a BM25 victory can be interpreted rather than
    celebrated.
    """
    from .retrieval import tokenize

    ratios: list[float] = []
    for p in pairs:
        chunk = chunks_by_id.get(p.gold_chunk_id)
        if chunk is None:
            continue
        q = set(tokenize(p.question))
        c = set(tokenize(chunk.text))
        if q:
            ratios.append(len(q & c) / len(q))
    if not ratios:
        return {"mean_overlap": 0.0, "n": 0.0}
    ratios.sort()
    return {
        "mean_overlap": sum(ratios) / len(ratios),
        "median_overlap": ratios[len(ratios) // 2],
        "n": float(len(ratios)),
    }
