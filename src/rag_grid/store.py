"""Vector storage: FAISS (required) and an optional Turbopuffer backend.

IndexFlatIP with L2-normalized vectors is used deliberately: it is exact
search, so no approximate-nearest-neighbour recall error leaks into the
measurements. Introducing HNSW while chunking and embedding effects are what
you are trying to measure would add approximation error to the signal.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .chunking import Chunk
from .config import CACHE_DIR


@dataclass
class SearchHit:
    chunk_id: str
    score: float


class FaissStore:
    """Exact inner-product index over L2-normalized vectors (== cosine)."""

    def __init__(self, dim: int):
        import faiss

        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.chunk_ids: list[str] = []

    def add(self, chunk_ids: Sequence[str], vectors: np.ndarray) -> None:
        if vectors.shape[0] != len(chunk_ids):
            raise ValueError("chunk_ids and vectors length mismatch")
        if vectors.shape[1] != self.dim:
            raise ValueError(
                f"vector dim {vectors.shape[1]} != index dim {self.dim}"
            )
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.chunk_ids.extend(chunk_ids)

    def search(self, query: np.ndarray, k: int) -> list[SearchHit]:
        if self.index.ntotal == 0:
            return []
        k = min(k, self.index.ntotal)
        q = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        scores, idxs = self.index.search(q, k)
        return [
            SearchHit(self.chunk_ids[i], float(s))
            for s, i in zip(scores[0], idxs[0])
            if i >= 0
        ]

    @property
    def size(self) -> int:
        return self.index.ntotal

    def save(self, path: Path) -> None:
        import faiss

        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "index.faiss"))
        (path / "chunk_ids.json").write_text(json.dumps(self.chunk_ids))

    @classmethod
    def load(cls, path: Path) -> "FaissStore":
        import faiss

        index = faiss.read_index(str(path / "index.faiss"))
        store = cls.__new__(cls)
        store.index = index
        store.dim = index.d
        store.chunk_ids = json.loads((path / "chunk_ids.json").read_text())
        return store


class TurbopufferStore:
    """Optional cloud backend.

    Deliberately not wired into the grid. With identical embeddings it returns
    the same ranking as FAISS modulo ANN parameters, so its value here is
    testing filtered search at scale, not retrieval accuracy. Enable only once
    the local path is green.
    """

    def __init__(self, namespace: str):
        api_key = os.environ.get("TURBOPUFFER_API_KEY")
        if not api_key:
            raise RuntimeError("TURBOPUFFER_API_KEY is not set")
        import turbopuffer as tpuf  # noqa: F401  (optional dependency)

        tpuf.api_key = api_key
        self.ns = tpuf.Namespace(namespace)

    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        self.ns.upsert(
            ids=[c.chunk_id for c in chunks],
            vectors=[v.tolist() for v in vectors],
            attributes={
                "doc_id": [c.doc_id for c in chunks],
                "company_name": [c.company_name for c in chunks],
                "major_industry": [c.major_industry for c in chunks],
                "content_type": [c.content_type for c in chunks],
            },
        )

    def search(self, query: np.ndarray, k: int) -> list[SearchHit]:
        res = self.ns.query(vector=query.tolist(), top_k=k,
                            distance_metric="cosine_distance")
        return [SearchHit(r.id, 1.0 - r.dist) for r in res]


def index_path(chunking_name: str, embedding_name: str) -> Path:
    return CACHE_DIR / "faiss" / f"{chunking_name}__{embedding_name}"
