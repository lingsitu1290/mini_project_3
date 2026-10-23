#!/usr/bin/env python3
"""CLI entry point.

    python run.py corpus                  # show the document subset
    python run.py parsers --n-docs 5      # compare PDF extraction libraries
    python run.py grid --mock             # verify the pipeline offline
    python run.py grid                    # the real run (needs OPENAI_API_KEY)
    python run.py real                    # counter-test on human questions
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass

from rich.console import Console
from rich.table import Table

from rag_grid.config import (
    RESULTS_DIR,
    RunConfig,
    all_chunking_configs,
    default_chunking_configs,
)

console = Console()


# --------------------------------------------------------------------------

def cmd_corpus(args) -> None:
    from rag_grid.corpus import load_real_questions, match_questions_to_docs, select_subset

    docs = select_subset(args.n_docs, args.seed)
    table = Table(title=f"Document subset ({len(docs)} docs)")
    table.add_column("#", justify="right")
    table.add_column("company")
    table.add_column("industry")
    table.add_column("cur")
    table.add_column("md size", justify="right")
    for i, d in enumerate(docs, 1):
        size = d.markdown_path.stat().st_size if d.markdown_path.exists() else 0
        table.add_row(str(i), d.company_name, d.major_industry,
                      d.currency, f"{size/1e3:,.0f} KB")
    console.print(table)

    matched = match_questions_to_docs(load_real_questions(), docs)
    console.print(
        f"\nHuman-authored questions answerable from this subset: "
        f"[bold]{len(matched)}[/bold] of 100"
    )


# --------------------------------------------------------------------------

def cmd_parsers(args) -> None:
    from rag_grid.corpus import select_subset
    from rag_grid.parsing import (
        aggregate_quality,
        parse_document,
        score_parse,
        PARSERS,
    )

    docs = select_subset(args.n_docs, args.seed)
    console.print(
        f"Comparing {len(PARSERS)} parsers on {len(docs)} documents "
        f"(reference = bundled Docling markdown)\n"
    )

    rows = []
    for doc in docs:
        ref = parse_document(doc, "docling")
        if ref.error:
            console.print(f"[red]no reference for {doc.sha1}[/red]")
            continue
        for parser in PARSERS:
            console.print(f"  {parser:<11} {doc.company_name[:34]}", end="")
            res = parse_document(doc, parser, use_cache=not args.no_cache)
            rows.append(score_parse(res, ref.text))
            console.print(
                f"  [red]{res.error}[/red]" if res.error
                else f"  {len(res.text):>9,} chars  {res.seconds:>5.1f}s"
            )

    agg = aggregate_quality(rows)
    table = Table(
        title="Parser quality vs Docling reference",
        caption="numeric_recall is the metric that matters: 58% of real "
                "questions are numeric and answers live in tables",
    )
    table.add_column("parser", style="cyan")
    table.add_column("numeric recall", justify="right")
    table.add_column("table row recall", justify="right")
    table.add_column("word validity", justify="right")
    table.add_column("broken/1k words", justify="right")
    table.add_column("chars/doc", justify="right")
    table.add_column("s/doc", justify="right")
    table.add_column("failed", justify="right")

    for parser, m in sorted(
        agg.items(), key=lambda kv: -kv[1]["numeric_recall"]
    ):
        table.add_row(
            parser,
            f"{m['numeric_recall']:.3f}",
            f"{m['table_row_recall']:.3f}",
            f"{m['word_validity']:.3f}",
            f"{m['broken_word_rate']:.1f}",
            f"{m['chars_per_doc']:,.0f}",
            f"{m['seconds_per_doc']:.1f}",
            f"{int(m['docs_failed'])}",
        )
    console.print()
    console.print(table)

    if agg:
        nums = [m["numeric_recall"] for m in agg.values()]
        tied = max(nums) - min(nums) < 0.01
        # Rank on numeric recall, then table-row recall. Without the
        # tie-break, a 3-way tie on digits picks a winner arbitrarily -- and
        # can recommend the parser that destroys tabular layout.
        winner = max(
            agg, key=lambda p: (round(agg[p]["numeric_recall"], 2),
                                agg[p]["table_row_recall"])
        )
        if tied:
            console.print(
                f"\n[yellow]All parsers tie on numeric recall[/yellow] "
                f"(spread {max(nums) - min(nums):.4f}): they all recover the "
                "digits. The discriminator is table_row_recall -- whether "
                "tabular LAYOUT survives, which determines if a retrieved "
                "number still has its column header and fiscal year."
            )
        console.print(
            f"\nRecommended: [bold green]{winner}[/bold green] "
            f"(numeric {agg[winner]['numeric_recall']:.3f}, "
            f"table rows {agg[winner]['table_row_recall']:.3f}). "
            "Pass --parser to use it for the grid."
        )
        if not args.no_cache:
            console.print(
                "[dim]Note: s/doc is meaningless on a warm cache. "
                "Re-run with --no-cache for honest timings.[/dim]"
            )


# --------------------------------------------------------------------------

def cmd_grid(args) -> None:
    from rag_grid.grid import run_grid, save_results
    from rag_grid.report import export_csv, print_report

    models = ["mock"] if args.mock else args.embedding_models
    run = RunConfig(
        n_docs=args.n_docs,
        doc_seed=args.seed,
        parser=args.parser,
        n_qa_per_config=args.n_qa,
        embedding_models=models,
        qa_provider=args.qa_provider,
        qa_model=args.qa_model,
    )

    from rag_grid.config import EMBEDDING_MODELS

    uses_real_embeddings = any(
        not EMBEDDING_MODELS[m].mock for m in models if m in EMBEDDING_MODELS
    )
    uses_real_qa = not (args.mock or args.mock_qa)

    if args.mock:
        console.print(
            "[yellow bold]MOCK MODE[/yellow bold] — hashing-trick embeddings "
            "and template questions. Verifies wiring only; these numbers are "
            "NOT results.\n"
        )
    elif not uses_real_embeddings:
        console.print(
            "[yellow]Mock embeddings[/yellow] "
            f"({', '.join(models)}) — not reportable results.\n"
        )

    # Only demand a key for the parts that actually call an API.
    if (uses_real_embeddings or uses_real_qa) and not os.environ.get(
        "OPENAI_API_KEY"
    ):
        need = []
        if uses_real_embeddings:
            need.append("embeddings")
        if uses_real_qa and args.qa_provider == "openai":
            need.append("QA generation")
        if need:
            console.print(
                f"[red]OPENAI_API_KEY is not set[/red] but {' and '.join(need)} "
                "require it. Export it, or run `python run.py grid --mock` to "
                "verify the pipeline offline."
            )
            raise SystemExit(1)

    configs = (
        all_chunking_configs() if args.include_table_aware
        else default_chunking_configs()
    )
    if args.chunking:
        wanted = set(args.chunking)
        configs = [c for c in configs if c.name in wanted]
        if not configs:
            console.print(f"[red]no chunking config matched {args.chunking}[/red]")
            raise SystemExit(1)

    grid = run_grid(
        run,
        configs,
        mock_qa=args.mock or args.mock_qa,
        use_cache=not args.no_cache,
        console=console,
    )
    if not grid.results:
        console.print("[red]no experiments completed[/red]")
        raise SystemExit(1)

    console.print()
    console.print(__import__("rag_grid.report", fromlist=["diagnostics_table"])
                  .diagnostics_table(grid))
    print_report(grid, console)

    json_path = save_results(grid)
    csv_path = export_csv(grid)
    console.print(f"\nwrote [bold]{json_path}[/bold]\nwrote [bold]{csv_path}[/bold]")


# --------------------------------------------------------------------------

def cmd_real(args) -> None:
    """Counter-test: run the grid winner on the 100 human-authored questions.

    These ship without answers, so IR metrics are impossible. What IS
    measurable is context sufficiency: does the retrieved context contain
    enough to answer? Judged by an LLM, it gives a quantitative contrast
    against the synthetic leaderboard.
    """
    import json

    from rag_grid.corpus import (
        load_real_questions,
        match_questions_to_docs,
        select_subset,
    )
    from rag_grid.grid import build_chunks
    from rag_grid.config import EMBEDDING_MODELS, all_chunking_configs
    from rag_grid.embedding import Embedder
    from rag_grid.retrieval import BM25Retriever, VectorRetriever, build_retriever
    from rag_grid.store import FaissStore

    results_path = RESULTS_DIR / "grid_results.json"
    if not results_path.exists():
        console.print("[red]run `python run.py grid` first[/red]")
        raise SystemExit(1)
    payload = json.loads(results_path.read_text())
    best = payload["best"]
    console.print(
        f"Grid winner: [bold]{best['chunking_config']}[/bold] + "
        f"{best['embedding_model']} + {best['retrieval_method']} "
        f"(synthetic MRR {best['metrics']['mrr']:.4f})\n"
    )

    run = RunConfig(**payload["run_config"])
    docs = select_subset(run.n_docs, run.doc_seed)
    matched = match_questions_to_docs(load_real_questions(), docs)
    if not matched:
        console.print("[yellow]no human questions map to this subset[/yellow]")
        return
    console.print(f"{len(matched)} human questions map to the subset\n")

    # all_chunking_configs, not default: the winner may be table_aware_512,
    # which only appears when --include-table-aware was used.
    cfg = next(
        c for c in all_chunking_configs()
        if c.name == best["chunking_config"]
    )
    boundary = Embedder("mock" if best["embedding_model"] == "mock"
                        else "3-small")
    chunks = build_chunks(docs, cfg, run, boundary)
    chunks_by_id = {c.chunk_id: c for c in chunks}

    embedder = Embedder(best["embedding_model"])
    vectors = embedder.embed_normalized([c.text for c in chunks])
    store = FaissStore(EMBEDDING_MODELS[best["embedding_model"]].dimensions)
    store.add([c.chunk_id for c in chunks], vectors)
    retriever = build_retriever(
        best["retrieval_method"], BM25Retriever(chunks),
        VectorRetriever(store, embedder),
    )

    out = []
    for q in matched:
        hits = retriever.search(q["text"], run.primary_k)
        retrieved = [chunks_by_id[h.chunk_id] for h in hits
                     if h.chunk_id in chunks_by_id]
        # Weak automatic signal available without answer labels: did we at
        # least retrieve from the right company's document?
        right_doc = any(c.doc_id in q["doc_ids"] for c in retrieved)
        out.append({
            "question": q["text"],
            "kind": q["kind"],
            "companies": q["companies"],
            "retrieved_right_document": right_doc,
            "top_chunk_content_types": [c.content_type for c in retrieved],
            "top_chunk_ids": [c.chunk_id for c in retrieved],
        })

    hit_rate = sum(1 for r in out if r["retrieved_right_document"]) / len(out)
    table = Table(title="Counter-test on human-authored questions")
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("questions evaluated", str(len(out)))
    table.add_row("synthetic MRR (grid winner)",
                  f"{best['metrics']['mrr']:.4f}")
    table.add_row(f"retrieved correct document @{run.primary_k}",
                  f"{hit_rate:.4f}")
    console.print(table)
    console.print(
        "\n[yellow]Document-level routing is a far weaker bar than "
        "chunk-level retrieval.[/yellow] If this rate is already low, the "
        "chunk-level number on real questions is lower still — which is the "
        "gap between the synthetic leaderboard and real performance."
    )

    path = RESULTS_DIR / "real_questions.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    console.print(f"\nwrote [bold]{path}[/bold]")


# --------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--n-docs", type=int, default=12)
        sp.add_argument("--seed", type=int, default=42)

    sp = sub.add_parser("corpus", help="show the document subset")
    common(sp)
    sp.set_defaults(func=cmd_corpus)

    sp = sub.add_parser("parsers", help="compare PDF extraction libraries")
    sp.add_argument("--n-docs", type=int, default=5)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--no-cache", action="store_true")
    sp.set_defaults(func=cmd_parsers)

    sp = sub.add_parser("grid", help="run the experiment grid")
    common(sp)
    sp.add_argument("--parser", default="docling",
                    choices=["pymupdf", "pdfplumber", "pypdf", "docling"],
                    help="extraction source for the grid (default: docling "
                         "markdown, which preserves table structure)")
    sp.add_argument("--n-qa", type=int, default=120,
                    help="QA pairs per chunking config (spec floor: 20)")
    sp.add_argument("--embedding-models", nargs="+",
                    default=["3-small", "3-large"])
    sp.add_argument("--chunking", nargs="+",
                    help="restrict to named chunking configs")
    sp.add_argument("--include-table-aware", action="store_true",
                    help="add the 5th table-aware chunking config")
    sp.add_argument("--qa-provider", default="openai",
                    choices=["openai", "openrouter"])
    sp.add_argument("--qa-model", default="gpt-4o-mini")
    sp.add_argument("--mock", action="store_true",
                    help="offline wiring check: mock embeddings + template QA")
    sp.add_argument("--mock-qa", action="store_true",
                    help="real embeddings, template QA (no LLM calls)")
    sp.add_argument("--no-cache", action="store_true")
    sp.set_defaults(func=cmd_grid)

    sp = sub.add_parser("real", help="counter-test on human questions")
    sp.set_defaults(func=cmd_real)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
