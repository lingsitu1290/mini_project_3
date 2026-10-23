"""Corpus loading and document subset selection.

The dataset is the Enterprise RAG Challenge corpus (TimeToAct, Feb 2025):
100 annual reports as PDFs plus Docling markdown conversions, with
`subset.json` carrying per-document metadata and `questions.json` carrying
100 human-authored questions (no answers).
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .config import dataset_dir


@dataclass
class Document:
    sha1: str
    company_name: str
    major_industry: str
    currency: str
    pdf_path: Path
    markdown_path: Path
    attributes: dict[str, bool]

    @property
    def doc_id(self) -> str:
        return self.sha1


def _subset_records() -> list[dict]:
    path = dataset_dir() / "subset.json"
    if not path.exists():
        raise FileNotFoundError(
            f"subset.json not found at {path}. Download the dataset first:\n"
            "  python -c \"import kagglehub; "
            "print(kagglehub.dataset_download('rrr3try/enterprise-rag-markdown'))\"\n"
            "then set RAG_DATASET_DIR to the printed path."
        )
    return json.loads(path.read_text())


def load_all_documents() -> list[Document]:
    root = dataset_dir()
    md_root = root / "EnterpriseRAG_2025_02_markdown"
    docs: list[Document] = []
    for rec in _subset_records():
        sha1 = rec["sha1"]
        attrs = {
            k: v
            for k, v in rec.items()
            if k.startswith(("has_", "mentions_")) and isinstance(v, bool)
        }
        docs.append(
            Document(
                sha1=sha1,
                company_name=rec["company_name"],
                major_industry=rec["major_industry"],
                currency=rec.get("cur", ""),
                pdf_path=root / f"{sha1}.pdf",
                markdown_path=md_root / sha1 / f"{sha1}.md",
                attributes=attrs,
            )
        )
    return docs


def select_subset(n_docs: int, seed: int = 42) -> list[Document]:
    """Pick `n_docs` documents stratified by major_industry.

    The corpus skews hard (Financial Services 23, Technology 21, Healthcare
    17 of 100), so a uniform random draw would over-weight finance. Round-robin
    across industries keeps the subset representative and makes the industry
    metadata filter meaningful.
    """
    docs = load_all_documents()
    if n_docs >= len(docs):
        return docs

    by_industry: dict[str, list[Document]] = defaultdict(list)
    for d in docs:
        by_industry[d.major_industry].append(d)

    rng = random.Random(seed)
    for group in by_industry.values():
        rng.shuffle(group)

    # Round-robin over industries ordered by size (largest first) so the
    # dominant industries are represented but cannot crowd out the tail.
    order = sorted(by_industry, key=lambda k: -len(by_industry[k]))
    selected: list[Document] = []
    idx = 0
    while len(selected) < n_docs:
        progressed = False
        for industry in order:
            group = by_industry[industry]
            if idx < len(group):
                selected.append(group[idx])
                progressed = True
                if len(selected) == n_docs:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def load_real_questions() -> list[dict]:
    """The 100 human-authored competition questions.

    These ship WITHOUT answers (labels were withheld for scoring), so they
    cannot be used for IR metrics directly. They are used by
    scripts/04_real_questions.py as a counter-test on the grid winner.
    """
    path = dataset_dir() / "questions.json"
    return json.loads(path.read_text())


def match_questions_to_docs(
    questions: list[dict], docs: list[Document]
) -> list[dict]:
    """Attach the document each real question refers to, when it is in-subset.

    Every one of the 100 questions names a company present in subset.json.
    Matching is done on a prefix of the company name because questions use
    slight variants ("Incyte Corporatio..." truncated in comparison lists).
    """
    out = []
    for q in questions:
        text = q["text"].lower()
        hits = [d for d in docs if d.company_name.lower()[:18] in text]
        if hits:
            out.append(
                {**q, "doc_ids": [d.sha1 for d in hits],
                 "companies": [d.company_name for d in hits]}
            )
    return out
