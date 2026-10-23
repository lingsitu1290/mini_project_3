"""IR metrics.

Implemented for the general multi-relevant case, but note what the spec's
design implies: with exactly one ground-truth chunk per question these are not
independent measurements.

  AP for a single relevant item at rank r = precision@r = 1/r = RR
    => MAP is mathematically IDENTICAL to MRR
  NDCG@k with one relevant item = 1/log2(r+1)
    => a monotone transform of the same rank
  Recall@k = fraction with r <= k
  Precision@k = Recall@k / k, hence capped at 1/k

All four are views of one quantity: the rank distribution of the gold chunk.
`metric_independence_note()` renders this for the report so the numbers are
not read as four corroborating results.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Iterable, Sequence


@dataclass
class QueryResult:
    """One query's retrieved ranking plus its ground truth."""

    question_id: str
    retrieved_ids: list[str]
    gold_ids: set[str]
    content_type: str = "prose"

    @property
    def first_relevant_rank(self) -> int | None:
        for rank, cid in enumerate(self.retrieved_ids, start=1):
            if cid in self.gold_ids:
                return rank
        return None


# --------------------------------------------------------------------------
# Per-query metrics
# --------------------------------------------------------------------------

def recall_at_k(res: QueryResult, k: int) -> float:
    if not res.gold_ids:
        return 0.0
    hits = sum(1 for cid in res.retrieved_ids[:k] if cid in res.gold_ids)
    return hits / len(res.gold_ids)


def precision_at_k(res: QueryResult, k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for cid in res.retrieved_ids[:k] if cid in res.gold_ids)
    return hits / k


def reciprocal_rank(res: QueryResult) -> float:
    r = res.first_relevant_rank
    return 1.0 / r if r else 0.0


def average_precision(res: QueryResult) -> float:
    if not res.gold_ids:
        return 0.0
    hits = 0
    total = 0.0
    for rank, cid in enumerate(res.retrieved_ids, start=1):
        if cid in res.gold_ids:
            hits += 1
            total += hits / rank
    return total / len(res.gold_ids)


def ndcg_at_k(res: QueryResult, k: int) -> float:
    dcg = 0.0
    for rank, cid in enumerate(res.retrieved_ids[:k], start=1):
        if cid in res.gold_ids:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(res.gold_ids), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------

def evaluate(
    results: Sequence[QueryResult], k_values: Sequence[int] = (1, 3, 5, 10)
) -> dict[str, float]:
    if not results:
        return {}
    n = len(results)
    out: dict[str, float] = {
        "n_queries": float(n),
        "mrr": sum(reciprocal_rank(r) for r in results) / n,
        "map": sum(average_precision(r) for r in results) / n,
    }
    for k in k_values:
        out[f"recall@{k}"] = sum(recall_at_k(r, k) for r in results) / n
        out[f"precision@{k}"] = sum(precision_at_k(r, k) for r in results) / n
        out[f"ndcg@{k}"] = sum(ndcg_at_k(r, k) for r in results) / n
    return out


def per_query_scores(
    results: Sequence[QueryResult], metric: str, k: int = 5
) -> list[float]:
    """Per-query values, for paired statistical comparison between configs."""
    if metric == "mrr":
        return [reciprocal_rank(r) for r in results]
    if metric == "map":
        return [average_precision(r) for r in results]
    if metric.startswith("recall"):
        return [recall_at_k(r, k) for r in results]
    if metric.startswith("ndcg"):
        return [ndcg_at_k(r, k) for r in results]
    if metric.startswith("precision"):
        return [precision_at_k(r, k) for r in results]
    raise ValueError(f"unknown metric: {metric}")


def breakdown_by_content_type(
    results: Sequence[QueryResult], k_values: Sequence[int] = (5,)
) -> dict[str, dict[str, float]]:
    """Scores split by the content type of the gold chunk.

    This is where table-shredding shows up: questions whose answer lives in a
    table score materially worse under fixed-size chunking, and averaging
    hides it.
    """
    groups: dict[str, list[QueryResult]] = {}
    for r in results:
        groups.setdefault(r.content_type, []).append(r)
    return {ct: evaluate(rs, k_values) for ct, rs in sorted(groups.items())}


# --------------------------------------------------------------------------
# Paired significance
# --------------------------------------------------------------------------

def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap on per-query score differences.

    Valid because configurations within a chunking config are scored on the
    SAME question set. Returns the mean difference, a 95% interval, and a
    two-sided p-value for H0: mean difference == 0.
    """
    if len(a) != len(b):
        raise ValueError("paired comparison requires equal-length inputs")
    if not a:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}

    diffs = [x - y for x, y in zip(a, b)]
    observed = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    n = len(diffs)

    means: list[float] = []
    for _ in range(n_resamples):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()

    lo = means[int(0.025 * n_resamples)]
    hi = means[int(0.975 * n_resamples) - 1]
    # Two-sided p-value by centring the bootstrap distribution on zero.
    centred = [m - observed for m in means]
    extreme = sum(1 for m in centred if abs(m) >= abs(observed))
    return {
        "mean_diff": observed,
        "ci_low": lo,
        "ci_high": hi,
        "p_value": extreme / n_resamples,
    }


def metric_independence_note(metrics: dict[str, float]) -> str:
    """Explain the MAP == MRR identity using the run's own numbers."""
    mrr = metrics.get("mrr", 0.0)
    mp = metrics.get("map", 0.0)
    if abs(mrr - mp) < 1e-9:
        return (
            f"MAP ({mp:.4f}) == MRR ({mrr:.4f}) exactly: with one gold chunk "
            "per question, average precision reduces to the reciprocal rank. "
            "These are one measurement, not two."
        )
    return (
        f"MAP ({mp:.4f}) differs from MRR ({mrr:.4f}), which means at least "
        "one question has multiple gold chunks."
    )


def targets_report(metrics: dict[str, float], targets: dict[str, float]
                   ) -> list[tuple[str, float, float, bool]]:
    rows = []
    for name, target in targets.items():
        value = metrics.get(name, 0.0)
        rows.append((name, value, target, value >= target))
    return rows
