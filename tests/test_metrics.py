"""Metric correctness tests, including the MAP == MRR identity.

Run: python -m pytest tests/ -q      (or: python tests/test_metrics.py)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag_grid.metrics import (  # noqa: E402
    QueryResult,
    average_precision,
    evaluate,
    ndcg_at_k,
    paired_bootstrap,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def qr(retrieved, gold, ct="prose"):
    return QueryResult("q", list(retrieved), set(gold), ct)


def test_rank_one():
    r = qr(["a", "b", "c"], ["a"])
    assert r.first_relevant_rank == 1
    assert reciprocal_rank(r) == 1.0
    assert recall_at_k(r, 5) == 1.0
    assert precision_at_k(r, 5) == 0.2
    assert ndcg_at_k(r, 5) == 1.0


def test_rank_three():
    r = qr(["x", "y", "a", "z"], ["a"])
    assert r.first_relevant_rank == 3
    assert reciprocal_rank(r) == 1 / 3
    assert recall_at_k(r, 2) == 0.0
    assert recall_at_k(r, 3) == 1.0
    assert precision_at_k(r, 3) == 1 / 3
    assert math.isclose(ndcg_at_k(r, 5), 1 / math.log2(4))


def test_not_found():
    r = qr(["x", "y"], ["a"])
    assert r.first_relevant_rank is None
    assert reciprocal_rank(r) == 0.0
    assert average_precision(r) == 0.0
    assert ndcg_at_k(r, 5) == 0.0


def test_map_equals_mrr_for_single_gold():
    """The identity the spec's design implies: AP == RR when |gold| == 1."""
    cases = [
        qr(["a", "b", "c"], ["a"]),
        qr(["b", "a", "c"], ["a"]),
        qr(["b", "c", "a"], ["a"]),
        qr(["b", "c", "d"], ["a"]),
    ]
    for r in cases:
        assert math.isclose(average_precision(r), reciprocal_rank(r)), r
    m = evaluate(cases, (1, 3, 5))
    assert math.isclose(m["map"], m["mrr"])


def test_precision_capped_at_one_over_k():
    """Spec note: with one gold chunk, P@k maxes out at 1/k."""
    r = qr(["a", "b", "c", "d", "e"], ["a"])
    for k in (1, 3, 5, 10):
        assert precision_at_k(r, k) <= 1.0 / k + 1e-12


def test_multi_gold_map_differs_from_mrr():
    """With 2 gold chunks AP is a genuine average, so the identity breaks."""
    r = qr(["a", "x", "b", "y"], ["a", "b"])
    assert reciprocal_rank(r) == 1.0
    # hits at ranks 1 and 3 -> (1/1 + 2/3) / 2
    assert math.isclose(average_precision(r), (1.0 + 2 / 3) / 2)
    assert not math.isclose(average_precision(r), reciprocal_rank(r))


def test_recall_multi_gold():
    r = qr(["a", "x", "b"], ["a", "b"])
    assert recall_at_k(r, 1) == 0.5
    assert recall_at_k(r, 3) == 1.0


def test_ndcg_ideal_with_multi_gold():
    r = qr(["a", "b", "x"], ["a", "b"])
    assert math.isclose(ndcg_at_k(r, 3), 1.0)


def test_reference_reconstruction():
    """Reproduce the spec's reference numbers from a rank distribution.

    The reference reports MRR 0.963 / MAP 0.963 / NDCG@5 0.975 / Recall@5
    1.000. That is consistent with ~93% of questions placing the gold chunk
    at rank 1 and the remainder at rank 2 -- i.e. one quantity, four views.
    """
    n = 1000
    n_rank1 = 926
    cases = [qr(["a"], ["a"]) for _ in range(n_rank1)]
    cases += [qr(["x", "a"], ["a"]) for _ in range(n - n_rank1)]
    m = evaluate(cases, (5,))
    assert abs(m["mrr"] - 0.963) < 0.002
    assert math.isclose(m["map"], m["mrr"])
    assert abs(m["ndcg@5"] - 0.975) < 0.004
    assert m["recall@5"] == 1.0


def test_paired_bootstrap_detects_difference():
    a = [1.0] * 50
    b = [0.0] * 50
    st = paired_bootstrap(a, b, n_resamples=500, seed=1)
    assert math.isclose(st["mean_diff"], 1.0)
    assert st["p_value"] < 0.05


def test_paired_bootstrap_no_difference():
    a = [0.5] * 40
    b = [0.5] * 40
    st = paired_bootstrap(a, b, n_resamples=500, seed=1)
    assert st["mean_diff"] == 0.0
    assert st["p_value"] >= 0.05


def test_paired_bootstrap_length_mismatch():
    try:
        paired_bootstrap([1.0], [1.0, 2.0])
    except ValueError:
        return
    raise AssertionError("expected ValueError on unequal lengths")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as exc:
            failed += 1
            print(f"  FAIL  {fn.__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
