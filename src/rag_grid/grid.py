"""Grid orchestration.

Loop nesting is deliberate and is where the cost savings live:

    for chunking config:                  # chunk once, generate QA once
        for embedding model:              # build FAISS index once  (EXPENSIVE)
            for retrieval method:         # free -- reuses the built index
                evaluate

Retrieval methods, and any k, need no re-embedding once an index exists, so
the nominal 4 x 2 x 3 grid costs only 8 index builds rather than 24.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

from .chunking import Chunk, chunk_document, has_markdown_tables
from .config import (
    CACHE_DIR,
    RESULTS_DIR,
    SEMANTIC_BOUNDARY_MODEL,
    ChunkingConfig,
    EMBEDDING_MODELS,
    RETRIEVAL_METHODS,
    RunConfig,
)
from .corpus import Document, select_subset
from .embedding import Embedder
from .metrics import (
    QueryResult,
    breakdown_by_content_type,
    evaluate,
    metric_independence_note,
)
from .parsing import parse_document
from .qagen import (
    QAGenerator,
    QAPair,
    lexical_overlap_report,
    load_qa,
    qa_cache_path,
    save_qa,
)
from .retrieval import BM25Retriever, VectorRetriever, build_retriever
from .store import FaissStore


@dataclass
class ExperimentResult:
    chunking_config: str
    chunking_strategy: str
    embedding_model: str
    retrieval_method: str
    n_chunks: int
    n_queries: int
    metrics: dict[str, float]
    content_breakdown: dict[str, dict[str, float]] = field(default_factory=dict)
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def config_id(self) -> str:
        return (
            f"{self.chunking_config}|{self.embedding_model}|"
            f"{self.retrieval_method}"
        )

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class GridRun:
    run: RunConfig
    chunking_configs: list[ChunkingConfig]
    results: list[ExperimentResult] = field(default_factory=list)
    per_query: dict[str, list[QueryResult]] = field(default_factory=dict)
    diagnostics: dict[str, dict] = field(default_factory=dict)
    documents: list[Document] = field(default_factory=list)


# --------------------------------------------------------------------------
# Chunk building (cached)
# --------------------------------------------------------------------------

def _chunk_cache_path(cfg_name: str, parser: str, n_docs: int) -> Path:
    return CACHE_DIR / "chunks" / f"{cfg_name}__{parser}__{n_docs}docs.json"


def build_chunks(
    docs: Sequence[Document],
    cfg: ChunkingConfig,
    run: RunConfig,
    semantic_embedder: Embedder | None = None,
    use_cache: bool = True,
) -> list[Chunk]:
    path = _chunk_cache_path(cfg.name, run.parser, len(docs))
    if use_cache and path.exists():
        return [Chunk(**d) for d in json.loads(path.read_text())]

    embed_fn = None
    if cfg.strategy == "semantic":
        if semantic_embedder is None:
            raise ValueError("semantic chunking needs a pinned embedder")
        embed_fn = semantic_embedder.embed

    chunks: list[Chunk] = []
    docs_with_tables = 0
    for doc in docs:
        parsed = parse_document(doc, run.parser)
        if parsed.error:
            print(f"  [warn] {run.parser} failed on {doc.sha1}: {parsed.error}")
            continue
        if has_markdown_tables(parsed.text):
            docs_with_tables += 1
        chunks.extend(chunk_document(doc, parsed.text, cfg, embed=embed_fn))

    if cfg.strategy == "table_aware" and docs_with_tables == 0:
        # Every document fell back to sentence chunking, so this config is a
        # duplicate of sentence_512 masquerading as a distinct comparison.
        raise ValueError(
            f"table_aware chunking found no markdown tables in any of "
            f"{len(docs)} documents under parser='{run.parser}'. Raw PDF "
            "parsers emit no pipe tables -- use parser='docling'."
        )

    if use_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([asdict(c) for c in chunks]))
    return chunks


# --------------------------------------------------------------------------
# Grid execution
# --------------------------------------------------------------------------

def run_grid(
    run: RunConfig,
    chunking_configs: Sequence[ChunkingConfig],
    mock_qa: bool = False,
    use_cache: bool = True,
    console=None,
) -> GridRun:
    def say(msg: str) -> None:
        if console is not None:
            console.print(msg)
        else:
            print(msg)

    docs = select_subset(run.n_docs, run.doc_seed)
    say(
        f"[bold]Corpus[/bold]: {len(docs)} docs, "
        f"{len({d.major_industry for d in docs})} industries, "
        f"parser={run.parser}"
    )

    grid = GridRun(run=run, chunking_configs=list(chunking_configs),
                   documents=docs)

    # Pinned embedder for semantic boundary detection, so the chunking axis
    # never entangles with the embedding axis.
    mock_mode = all(EMBEDDING_MODELS[m].mock for m in run.embedding_models)
    boundary_model = "mock" if mock_mode else SEMANTIC_BOUNDARY_MODEL
    semantic_embedder = Embedder(boundary_model)

    for cfg in chunking_configs:
        t0 = time.perf_counter()
        say(f"\n[bold cyan]chunking: {cfg.name}[/bold cyan] ({cfg.strategy})")
        chunks = build_chunks(
            docs, cfg, run, semantic_embedder, use_cache=use_cache
        )
        if not chunks:
            say(f"  [red]no chunks produced; skipping {cfg.name}[/red]")
            continue
        chunks_by_id = {c.chunk_id: c for c in chunks}
        say(f"  {len(chunks):,} chunks ({time.perf_counter()-t0:.1f}s)")

        # --- QA generation, once per chunking config -------------------
        qa_path = qa_cache_path(cfg.name, run.parser, len(docs), mock_qa)
        qa_pairs: list[QAPair] = []
        if use_cache and qa_path.exists():
            cached = load_qa(qa_path)
            # Guard against a stale cache whose gold ids no longer resolve.
            # Without this, a mismatch reads as a terrible score instead of a
            # bug, which is the worst possible failure mode for a benchmark.
            orphans = [
                p for p in cached if p.gold_chunk_id not in chunks_by_id
            ]
            if orphans:
                say(
                    f"  [yellow]discarding cached QA: "
                    f"{len(orphans)}/{len(cached)} gold chunk ids do not "
                    f"resolve against the current chunks[/yellow]"
                )
            else:
                qa_pairs = cached
                say(f"  QA: {len(qa_pairs)} pairs (cached)")
        if not qa_pairs:
            gen = QAGenerator(run, mock=mock_qa)
            qa_pairs = gen.generate(chunks, cfg, run.n_qa_per_config)
            save_qa(qa_pairs, qa_path)
            say(
                f"  QA: {len(qa_pairs)} pairs generated "
                f"({gen.rejected_unanswerable} rejected unanswerable, "
                f"{gen.rejected_error} errors)"
            )
        if not qa_pairs:
            say(f"  [red]no QA pairs; skipping {cfg.name}[/red]")
            continue

        overlap = lexical_overlap_report(qa_pairs, chunks_by_id)
        grid.diagnostics[cfg.name] = {
            "n_chunks": len(chunks),
            "n_qa": len(qa_pairs),
            "lexical_overlap": overlap,
            "content_type_mix": {
                ct: sum(1 for c in chunks if c.content_type == ct)
                for ct in ("prose", "table", "mixed")
            },
        }
        say(
            f"  question/gold-chunk lexical overlap: "
            f"{overlap.get('mean_overlap', 0):.3f} mean"
        )

        # BM25 is independent of the embedding model: build once per chunking.
        bm25 = BM25Retriever(chunks)

        for model_name in run.embedding_models:
            emb_cfg = EMBEDDING_MODELS[model_name]
            say(f"  [bold]embedding: {model_name}[/bold] ({emb_cfg.model})")
            embedder = Embedder(model_name)
            t1 = time.perf_counter()
            vectors = embedder.embed_normalized([c.text for c in chunks])
            store = FaissStore(emb_cfg.dimensions)
            store.add([c.chunk_id for c in chunks], vectors)
            say(
                f"    index: {store.size:,} vectors x {emb_cfg.dimensions}d "
                f"({time.perf_counter()-t1:.1f}s, "
                f"{store.size*emb_cfg.dimensions*4/1e6:.0f} MB)"
            )

            vector_r = VectorRetriever(store, embedder)

            for method in RETRIEVAL_METHODS:
                t2 = time.perf_counter()
                retriever = build_retriever(method, bm25, vector_r)
                query_results: list[QueryResult] = []
                for qa in qa_pairs:
                    hits = retriever.search(qa.question, run.max_k)
                    query_results.append(
                        QueryResult(
                            question_id=qa.question_id,
                            retrieved_ids=[h.chunk_id for h in hits],
                            gold_ids={qa.gold_chunk_id},
                            content_type=qa.content_type,
                        )
                    )

                m = evaluate(query_results, run.k_values)
                notes = []
                if method == "bm25" and len(run.embedding_models) > 1:
                    notes.append(
                        "BM25 is independent of the embedding model; this row "
                        "duplicates the other embedding model's BM25 row."
                    )
                res = ExperimentResult(
                    chunking_config=cfg.name,
                    chunking_strategy=cfg.strategy,
                    embedding_model=model_name,
                    retrieval_method=method,
                    n_chunks=len(chunks),
                    n_queries=len(query_results),
                    metrics=m,
                    content_breakdown=breakdown_by_content_type(
                        query_results, (run.primary_k,)
                    ),
                    seconds=time.perf_counter() - t2,
                    notes=notes,
                )
                grid.results.append(res)
                grid.per_query[res.config_id] = query_results
                say(
                    f"    {method:<7} MRR={m['mrr']:.4f} "
                    f"recall@5={m.get('recall@5', 0):.4f} "
                    f"ndcg@5={m.get('ndcg@5', 0):.4f} "
                    f"({res.seconds:.1f}s)"
                )

    return grid


def best_result(grid: GridRun, metric: str = "mrr") -> ExperimentResult | None:
    if not grid.results:
        return None
    return max(grid.results, key=lambda r: r.metrics.get(metric, 0.0))


def save_results(grid: GridRun, path: Path | None = None) -> Path:
    path = path or (RESULTS_DIR / "grid_results.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    best = best_result(grid)
    payload = {
        "run_config": grid.run.model_dump(),
        "chunking_configs": [c.model_dump() for c in grid.chunking_configs],
        "documents": [
            {"sha1": d.sha1, "company": d.company_name,
             "industry": d.major_industry}
            for d in grid.documents
        ],
        "n_experiments": len(grid.results),
        "results": [r.to_json() for r in grid.results],
        "diagnostics": grid.diagnostics,
        "best": best.to_json() if best else None,
        "metric_note": (
            metric_independence_note(best.metrics) if best else ""
        ),
    }
    path.write_text(json.dumps(payload, indent=2))
    return path
