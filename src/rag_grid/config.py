"""Configuration models and the experiment grid definition.

Everything that defines an experiment lives here as a Pydantic model so that
runs are reproducible and results can be keyed by configuration identity.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = PROJECT_ROOT / "results"

# The Kaggle dataset is referenced in place rather than copied into the repo
# (it is 728 MB). Override with RAG_DATASET_DIR if kagglehub cached elsewhere.
DEFAULT_DATASET_DIR = (
    Path.home()
    / ".cache/kagglehub/datasets/rrr3try/enterprise-rag-markdown/versions/3"
)


def dataset_dir() -> Path:
    return Path(os.environ.get("RAG_DATASET_DIR", DEFAULT_DATASET_DIR))


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------

ChunkStrategy = Literal["fixed_size", "sentence", "semantic", "table_aware"]


class ChunkingConfig(BaseModel):
    """One chunking configuration — a point on the chunking axis of the grid."""

    name: str
    strategy: ChunkStrategy
    # chunk_size/overlap are in CHARACTERS, matching the reference
    # implementation ("256 chars, 50 overlap"). Not tokens.
    chunk_size: int = 256
    overlap: int = 50
    # semantic only: percentile of inter-sentence distance that triggers a split
    breakpoint_percentile: float = 90.0

    @field_validator("overlap")
    @classmethod
    def _overlap_fits(cls, v: int, info) -> int:
        size = info.data.get("chunk_size", 256)
        if v >= size:
            raise ValueError(f"overlap ({v}) must be < chunk_size ({size})")
        return v

    @property
    def stride(self) -> int:
        return self.chunk_size - self.overlap


# --------------------------------------------------------------------------
# Embedding
# --------------------------------------------------------------------------

class EmbeddingConfig(BaseModel):
    name: str
    model: str
    dimensions: int
    # Deterministic offline stand-in used to verify pipeline wiring without
    # spending API budget. Never use mock results as reported metrics.
    mock: bool = False


EMBEDDING_MODELS: dict[str, EmbeddingConfig] = {
    "3-small": EmbeddingConfig(
        name="3-small", model="text-embedding-3-small", dimensions=1536
    ),
    "3-large": EmbeddingConfig(
        name="3-large", model="text-embedding-3-large", dimensions=3072
    ),
    "mock": EmbeddingConfig(
        name="mock", model="mock-hash-embedding", dimensions=256, mock=True
    ),
    # Second offline model, so the two-embedding-model grid shape
    # (4 x 2 x 3 = 24 experiments) can be verified without API spend.
    "mock2": EmbeddingConfig(
        name="mock2", model="mock-hash-embedding-128", dimensions=128,
        mock=True,
    ),
}

# Pinned for semantic chunking boundary detection. Held constant across the
# whole grid so that the chunking axis does not entangle with the embedding
# axis — otherwise the factorial design breaks.
SEMANTIC_BOUNDARY_MODEL = "3-small"


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------

RetrievalMethod = Literal["bm25", "vector", "hybrid"]

RETRIEVAL_METHODS: list[RetrievalMethod] = ["bm25", "vector", "hybrid"]

# Reciprocal Rank Fusion constant. 60 is the value from the original RRF paper
# and is standard; rank-based fusion avoids having to normalise BM25 scores
# against cosine similarities, which live on incompatible scales.
RRF_K = 60


# --------------------------------------------------------------------------
# Run configuration
# --------------------------------------------------------------------------

ParserName = Literal["pymupdf", "pdfplumber", "pypdf", "docling"]


class RunConfig(BaseModel):
    """Top-level knobs for a grid run."""

    # Corpus. 12 documents stratified by major_industry keeps embedding spend
    # and index size sane while still giving ~33k chunks of distractors.
    n_docs: int = 12
    doc_seed: int = 42

    # Which extraction source feeds the grid.
    #
    # Default is "docling" (the dataset's bundled markdown) because markdown
    # pipe tables are what make table structure visible: on raw PyMuPDF text
    # only 29 of 4,872 chunks classify as tabular versus 2,318 from markdown,
    # and the table_aware strategy has no tables to preserve at all. Since
    # 58% of the real questions are numeric, losing table structure would
    # discard the most important signal in this corpus.
    #
    # `python run.py parsers` is the separate PDF-extraction comparison; set
    # this to its winner to run the grid over raw PDF text instead.
    parser: ParserName = "docling"

    # QA generation. The spec floor is 20/config; 20 gives a standard error of
    # roughly +/-0.05-0.08 on MRR, which cannot separate 24 configurations.
    n_qa_per_config: int = 120
    qa_seed: int = 7
    qa_model: str = "gpt-4o-mini"
    qa_provider: Literal["openai", "openrouter"] = "openai"

    # Evaluation
    k_values: list[int] = Field(default_factory=lambda: [1, 3, 5, 10])
    primary_k: int = 5
    top_k_retrieve: int = 10

    embedding_models: list[str] = Field(
        default_factory=lambda: ["3-small", "3-large"]
    )

    @property
    def max_k(self) -> int:
        return max(max(self.k_values), self.top_k_retrieve)


def default_chunking_configs() -> list[ChunkingConfig]:
    """The 4 chunking configs that make up the chunking axis.

    fixed_256_50 mirrors the reference implementation exactly so results are
    comparable. table_aware is available as a 5th config (see
    `all_chunking_configs`) because this corpus is 123k table rows deep and
    fixed-size splitting orphans table headers.
    """
    return [
        ChunkingConfig(
            name="fixed_256_50", strategy="fixed_size", chunk_size=256, overlap=50
        ),
        ChunkingConfig(
            name="fixed_512_100", strategy="fixed_size", chunk_size=512, overlap=100
        ),
        ChunkingConfig(
            name="sentence_512", strategy="sentence", chunk_size=512, overlap=0
        ),
        ChunkingConfig(
            name="semantic_p90", strategy="semantic", chunk_size=512, overlap=0,
            breakpoint_percentile=90.0,
        ),
    ]


def all_chunking_configs() -> list[ChunkingConfig]:
    return default_chunking_configs() + [
        ChunkingConfig(
            name="table_aware_512",
            strategy="table_aware",
            chunk_size=512,
            overlap=50,
        )
    ]


# --------------------------------------------------------------------------
# Metric targets (from the spec)
# --------------------------------------------------------------------------

TARGETS: dict[str, float] = {
    "mrr": 0.85,
    "recall@5": 0.90,
    "map": 0.80,
    "ndcg@5": 0.85,
}
