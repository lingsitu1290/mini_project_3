"""Embedding with the OpenAI API, plus an on-disk cache and offline mock.

Two things matter for cost here. First, every vector is cached by
hash(text + model + dimensions), so re-running the grid costs nothing for
chunks that have already been embedded -- and the chunking configs overlap
heavily in content. Second, the embeddings endpoint accepts up to 2048 inputs
per request, so we batch inside requests and only then parallelise across
them; threading single-text requests would just burn rate limit.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import CACHE_DIR, EMBEDDING_MODELS, EmbeddingConfig

BATCH_SIZE = 512          # inputs per API request
MAX_WORKERS = 6           # concurrent requests
MAX_RETRIES = 6
# text-embedding-3-* hard limit is 8191 tokens; ~4 chars/token is a safe
# approximation for a guard whose only job is to prevent silent truncation.
MAX_CHARS_PER_INPUT = 8000


class EmbeddingCache:
    """Content-addressed vector cache backed by one .npy per model."""

    def __init__(self, cfg: EmbeddingConfig):
        self.cfg = cfg
        self.dir = CACHE_DIR / "embeddings" / cfg.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "index.json"
        self.vectors_path = self.dir / "vectors.npy"
        self._lock = threading.Lock()
        self._index: dict[str, int] = {}
        self._vectors: list[np.ndarray] = []
        self._load()

    def _load(self) -> None:
        if self.index_path.exists() and self.vectors_path.exists():
            self._index = json.loads(self.index_path.read_text())
            arr = np.load(self.vectors_path)
            self._vectors = [arr[i] for i in range(arr.shape[0])]

    def key(self, text: str) -> str:
        h = hashlib.sha256()
        h.update(self.cfg.model.encode())
        h.update(str(self.cfg.dimensions).encode())
        h.update(text.encode("utf-8", errors="replace"))
        return h.hexdigest()

    def get(self, text: str) -> np.ndarray | None:
        i = self._index.get(self.key(text))
        return None if i is None else self._vectors[i]

    def put_many(self, texts: Sequence[str], vecs: np.ndarray) -> None:
        with self._lock:
            for text, vec in zip(texts, vecs):
                k = self.key(text)
                if k in self._index:
                    continue
                self._index[k] = len(self._vectors)
                self._vectors.append(np.asarray(vec, dtype=np.float32))

    def flush(self) -> None:
        with self._lock:
            if not self._vectors:
                return
            np.save(self.vectors_path, np.vstack(self._vectors))
            self.index_path.write_text(json.dumps(self._index))


# --------------------------------------------------------------------------
# Offline mock
# --------------------------------------------------------------------------

def _mock_embed(texts: Sequence[str], dim: int) -> np.ndarray:
    """Deterministic hashing vectorizer, for wiring verification only.

    This is the hashing trick over word unigrams, not a learned model. It
    carries real lexical signal so a dry run produces plausible (non-zero)
    retrieval metrics and genuinely exercises the FAISS/BM25/fusion code --
    but it is NOT a semantic embedding. Never report mock metrics as results.
    """
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in text.lower().split():
            h = hashlib.blake2b(word.encode(), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % dim
            sign = 1.0 if h[4] & 1 else -1.0
            out[row, idx] += sign
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return out / norms


# --------------------------------------------------------------------------
# Embedder
# --------------------------------------------------------------------------

class Embedder:
    def __init__(self, model_name: str):
        if model_name not in EMBEDDING_MODELS:
            raise ValueError(
                f"unknown embedding model '{model_name}'. "
                f"Known: {sorted(EMBEDDING_MODELS)}"
            )
        self.cfg = EMBEDDING_MODELS[model_name]
        self.cache = EmbeddingCache(self.cfg)
        self._client = None
        self.api_calls = 0
        self.api_tokens_est = 0

    # -- client ---------------------------------------------------------
    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI

            key = os.environ.get("OPENAI_API_KEY")
            if not key:
                raise RuntimeError(
                    "OPENAI_API_KEY is not set. Either export it, or run with "
                    "--embedding-models mock to verify the pipeline offline."
                )
            self._client = OpenAI(api_key=key)
        return self._client

    # -- API ------------------------------------------------------------
    def _embed_batch_api(self, batch: Sequence[str]) -> np.ndarray:
        delay = 1.0
        last: Exception | None = None
        for attempt in range(MAX_RETRIES):
            try:
                resp = self.client.embeddings.create(
                    model=self.cfg.model,
                    input=list(batch),
                    dimensions=self.cfg.dimensions,
                )
                self.api_calls += 1
                self.api_tokens_est += resp.usage.total_tokens
                return np.asarray(
                    [d.embedding for d in resp.data], dtype=np.float32
                )
            except Exception as exc:  # rate limit / transient
                last = exc
                if attempt == MAX_RETRIES - 1:
                    break
                time.sleep(delay + random.uniform(0, 0.5))
                delay = min(delay * 2, 30.0)
        raise RuntimeError(f"embedding request failed after retries: {last}")

    # -- public ---------------------------------------------------------
    def embed(self, texts: Sequence[str], progress=None) -> np.ndarray:
        """Embed texts, serving cache hits and batching the misses."""
        texts = [t if t.strip() else " " for t in texts]
        guarded = [t[:MAX_CHARS_PER_INPUT] for t in texts]
        n_truncated = sum(1 for a, b in zip(texts, guarded) if len(a) != len(b))
        if n_truncated:
            # Surfaced rather than silent: a truncated chunk is a config whose
            # content was partly discarded, which would corrupt its metrics.
            print(
                f"  [warn] {n_truncated} input(s) exceeded "
                f"{MAX_CHARS_PER_INPUT} chars and were truncated"
            )

        vectors: list[np.ndarray | None] = [self.cache.get(t) for t in guarded]
        missing = [i for i, v in enumerate(vectors) if v is None]

        if missing:
            if self.cfg.mock:
                vecs = _mock_embed(
                    [guarded[i] for i in missing], self.cfg.dimensions
                )
                self.cache.put_many([guarded[i] for i in missing], vecs)
                for slot, i in enumerate(missing):
                    vectors[i] = vecs[slot]
            else:
                batches = [
                    missing[i : i + BATCH_SIZE]
                    for i in range(0, len(missing), BATCH_SIZE)
                ]

                def work(idxs: list[int]):
                    vecs = self._embed_batch_api([guarded[i] for i in idxs])
                    self.cache.put_many([guarded[i] for i in idxs], vecs)
                    return idxs, vecs

                with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                    for idxs, vecs in pool.map(work, batches):
                        for slot, i in enumerate(idxs):
                            vectors[i] = vecs[slot]
                        if progress is not None:
                            progress(len(idxs))

            self.cache.flush()

        arr = np.vstack([np.asarray(v, dtype=np.float32) for v in vectors])
        return arr

    def embed_normalized(self, texts: Sequence[str]) -> np.ndarray:
        """L2-normalized vectors, so FAISS inner product == cosine similarity."""
        arr = self.embed(texts)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms
