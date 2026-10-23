"""Rich console reporting and CSV export."""
from __future__ import annotations

import csv
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .config import RESULTS_DIR, TARGETS
from .grid import GridRun, best_result
from .metrics import (
    metric_independence_note,
    paired_bootstrap,
    per_query_scores,
    targets_report,
)


def results_table(grid: GridRun, sort_by: str = "mrr") -> Table:
    table = Table(
        title=f"Grid results — {len(grid.results)} experiments",
        caption="MAP is identical to MRR by construction (one gold chunk/query)",
    )
    table.add_column("chunking", style="cyan")
    table.add_column("embedding", style="magenta")
    table.add_column("retrieval", style="yellow")
    table.add_column("chunks", justify="right")
    table.add_column("n_q", justify="right")
    table.add_column("MRR", justify="right")
    table.add_column("R@5", justify="right")
    table.add_column("MAP", justify="right")
    table.add_column("NDCG@5", justify="right")
    table.add_column("P@5", justify="right")

    rows = sorted(
        grid.results, key=lambda r: -r.metrics.get(sort_by, 0.0)
    )
    best_id = rows[0].config_id if rows else None
    for r in rows:
        m = r.metrics
        style = "bold green" if r.config_id == best_id else None
        table.add_row(
            r.chunking_config,
            r.embedding_model,
            r.retrieval_method + (" *" if r.notes else ""),
            f"{r.n_chunks:,}",
            str(r.n_queries),
            f"{m.get('mrr', 0):.4f}",
            f"{m.get('recall@5', 0):.4f}",
            f"{m.get('map', 0):.4f}",
            f"{m.get('ndcg@5', 0):.4f}",
            f"{m.get('precision@5', 0):.4f}",
            style=style,
        )
    return table


def targets_table(metrics: dict[str, float]) -> Table:
    table = Table(title="Primary metric targets")
    table.add_column("metric")
    table.add_column("achieved", justify="right")
    table.add_column("target", justify="right")
    table.add_column("status", justify="center")
    for name, value, target, ok in targets_report(metrics, TARGETS):
        table.add_row(
            name,
            f"{value:.4f}",
            f"{target:.2f}",
            "[green]PASS[/green]" if ok else "[red]FAIL[/red]",
        )
    return table


def secondary_table(grid: GridRun) -> Table:
    strategies = {r.chunking_strategy for r in grid.results}
    models = {r.embedding_model for r in grid.results}
    min_qa = min((r.n_queries for r in grid.results), default=0)

    table = Table(title="Secondary requirements")
    table.add_column("requirement")
    table.add_column("achieved", justify="right")
    table.add_column("target", justify="right")
    table.add_column("status", justify="center")

    def row(label: str, got: float, want: float) -> None:
        table.add_row(
            label,
            f"{got:g}",
            f"{want:g}",
            "[green]PASS[/green]" if got >= want else "[red]FAIL[/red]",
        )

    row("configurations tested", len(grid.results), 12)
    row("chunking strategies", len(strategies), 3)
    row("embedding models", len(models), 2)
    row("QA pairs per config (min)", min_qa, 20)
    return table


def diagnostics_table(grid: GridRun) -> Table:
    table = Table(
        title="Diagnostics — read these before trusting the leaderboard"
    )
    table.add_column("chunking", style="cyan")
    table.add_column("chunks", justify="right")
    table.add_column("QA", justify="right")
    table.add_column("q/gold lexical overlap", justify="right")
    table.add_column("prose/table/mixed chunks")

    for name, d in grid.diagnostics.items():
        mix = d.get("content_type_mix", {})
        ov = d.get("lexical_overlap", {}).get("mean_overlap", 0.0)
        flag = " [red](high)[/red]" if ov >= 0.6 else ""
        table.add_row(
            name,
            f"{d.get('n_chunks', 0):,}",
            str(d.get("n_qa", 0)),
            f"{ov:.3f}{flag}",
            f"{mix.get('prose',0):,}/{mix.get('table',0):,}/{mix.get('mixed',0):,}",
        )
    return table


def content_breakdown_table(grid: GridRun, metric: str = "mrr") -> Table:
    """Table-sourced vs prose-sourced questions for the winning config."""
    best = best_result(grid, metric)
    table = Table(
        title=(
            "Winner, by gold-chunk content type — "
            "where table shredding shows up"
        )
    )
    table.add_column("content type")
    table.add_column("n_q", justify="right")
    table.add_column("MRR", justify="right")
    table.add_column("R@5", justify="right")
    if best is None:
        return table
    for ct, m in best.content_breakdown.items():
        table.add_row(
            ct,
            f"{int(m.get('n_queries', 0))}",
            f"{m.get('mrr', 0):.4f}",
            f"{m.get('recall@5', 0):.4f}",
        )
    return table


def retrieval_comparison_table(grid: GridRun) -> Table:
    """Paired bootstrap of vector vs BM25 within each chunking config."""
    table = Table(
        title="vector vs BM25 (paired bootstrap on MRR, same questions)"
    )
    table.add_column("chunking", style="cyan")
    table.add_column("embedding", style="magenta")
    table.add_column("Δ MRR (vec−bm25)", justify="right")
    table.add_column("95% CI", justify="right")
    table.add_column("p", justify="right")
    table.add_column("verdict")

    by_key = {r.config_id: r for r in grid.results}
    for r in grid.results:
        if r.retrieval_method != "vector":
            continue
        bm_id = f"{r.chunking_config}|{r.embedding_model}|bm25"
        if bm_id not in grid.per_query or r.config_id not in grid.per_query:
            continue
        a = per_query_scores(grid.per_query[r.config_id], "mrr")
        b = per_query_scores(grid.per_query[bm_id], "mrr")
        if len(a) != len(b):
            continue
        st = paired_bootstrap(a, b, n_resamples=2000)
        sig = st["p_value"] < 0.05
        verdict = (
            ("[green]vector wins[/green]" if st["mean_diff"] > 0
             else "[yellow]BM25 wins[/yellow]")
            if sig else "indistinguishable"
        )
        table.add_row(
            r.chunking_config,
            r.embedding_model,
            f"{st['mean_diff']:+.4f}",
            f"[{st['ci_low']:+.3f}, {st['ci_high']:+.3f}]",
            f"{st['p_value']:.3f}",
            verdict,
        )
    return table


def print_report(grid: GridRun, console: Console | None = None) -> None:
    console = console or Console()
    best = best_result(grid)

    console.print()
    console.print(results_table(grid))
    console.print()

    if best is not None:
        console.print(
            Panel(
                f"[bold]{best.chunking_config}[/bold] + "
                f"[bold]{best.embedding_model}[/bold] + "
                f"[bold]{best.retrieval_method}[/bold]\n"
                f"MRR {best.metrics.get('mrr', 0):.4f} · "
                f"Recall@5 {best.metrics.get('recall@5', 0):.4f} · "
                f"NDCG@5 {best.metrics.get('ndcg@5', 0):.4f}\n"
                f"{best.n_chunks:,} chunks from {len(grid.documents)} documents",
                title="Best configuration",
                border_style="green",
            )
        )
        console.print()
        console.print(targets_table(best.metrics))
        console.print()
        console.print(secondary_table(grid))
        console.print()
        console.print(content_breakdown_table(grid))
        console.print()
        console.print(retrieval_comparison_table(grid))
        console.print()
        console.print(
            Panel(
                metric_independence_note(best.metrics)
                + "\n\nScores are comparable WITHIN a chunking config "
                "(same question set). They are NOT comparable ACROSS "
                "chunking configs, because each config's questions were "
                "generated from its own chunks.\n\n"
                f"Corpus size is a difficulty knob: "
                f"{len(grid.documents)} documents indexed. Comparing these "
                "numbers to another implementation is only meaningful at "
                "equal document count.",
                title="How to read these numbers",
                border_style="yellow",
            )
        )


def export_csv(grid: GridRun, path: Path | None = None) -> Path:
    path = path or (RESULTS_DIR / "grid_results.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    metric_keys = sorted({k for r in grid.results for k in r.metrics})
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["chunking_config", "chunking_strategy", "embedding_model",
             "retrieval_method", "n_chunks", "n_queries"] + metric_keys
        )
        for r in grid.results:
            w.writerow(
                [r.chunking_config, r.chunking_strategy, r.embedding_model,
                 r.retrieval_method, r.n_chunks, r.n_queries]
                + [f"{r.metrics.get(k, '')}" for k in metric_keys]
            )
    return path
