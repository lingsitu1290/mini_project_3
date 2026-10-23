"""Retrieval methods: BM25 (lexical), vector (semantic), hybrid (RRF).

Note on the grid: BM25 does not depend on the embedding model, so within a
chunking config the BM25 row is identical for every embedding model. The
spec's 4 x 2 x 3 = 24 experiments therefore contain 8 BM25 rows of which only
4 are distinct. The duplicates are reported as required, and flagged in the
results table rather than silently presented as independent measurements.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .chunking import Chunk
from .config import RRF_K
from .embedding import Embedder
from .store import FaissStore, SearchHit

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens.

    Numbers are kept: on this corpus the answers are financial figures, and
    dropping digits would cripple BM25 on exactly the questions that matter.
    """
    return TOKEN_RE.findall(text.lower())


class BM25Retriever:
    def __init__(self, chunks: Sequence[Chunk]):
        from rank_bm25 import BM25Okapi

        self.chunk_ids = [c.chunk_id for c in chunks]
        corpus = [tokenize(c.text) for c in chunks]
        # rank_bm25 divides by average document length; an all-empty corpus
        # would raise, so guard it.
        if not any(corpus):
            corpus = [["_"] for _ in chunks]
        self.bm25 = BM25Okapi(corpus)

    def search(self, query: str, k: int) -> list[SearchHit]:
        scores = self.bm25.get_scores(tokenize(query))
        if len(scores) == 0:
            return []
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [SearchHit(self.chunk_ids[i], float(scores[i])) for i in top]


class VectorRetriever:
    def __init__(self, store: FaissStore, embedder: Embedder):
        self.store = store
        self.embedder = embedder

    def search(self, query: str, k: int) -> list[SearchHit]:
        vec = self.embedder.embed_normalized([query])[0]
        return self.store.search(vec, k)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[SearchHit]], k: int, rrf_k: int = RRF_K
) -> list[SearchHit]:
    """Fuse ranked lists by sum of 1/(rrf_k + rank).

    Rank-based fusion avoids having to normalise BM25 scores against cosine
    similarities, which live on incompatible scales and whose ranges shift
    with corpus size.
    """
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            fused[hit.chunk_id] = fused.get(hit.chunk_id, 0.0) + 1.0 / (
                rrf_k + rank
            )
    ordered = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
    return [SearchHit(cid, score) for cid, score in ordered]


class HybridRetriever:
    def __init__(self, bm25: BM25Retriever, vector: VectorRetriever,
                 candidate_k: int = 50):
        self.bm25 = bm25
        self.vector = vector
        # Fuse over a deeper candidate pool than we return, so a chunk ranked
        # 20th by one method can still surface in the top 5 after fusion.
        self.candidate_k = candidate_k

    def search(self, query: str, k: int) -> list[SearchHit]:
        pool = max(self.candidate_k, k)
        return reciprocal_rank_fusion(
            [self.bm25.search(query, pool), self.vector.search(query, pool)], k
        )


def build_retriever(method: str, bm25: BM25Retriever,
                    vector: VectorRetriever):
    if method == "bm25":
        return bm25
    if method == "vector":
        return vector
    if method == "hybrid":
        return HybridRetriever(bm25, vector)
    raise ValueError(f"unknown retrieval method: {method}")
