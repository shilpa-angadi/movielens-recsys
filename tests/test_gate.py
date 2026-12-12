"""The eval gate passes a real lift over popularity and fails a weak model."""

from __future__ import annotations

from mlens.evaluate import Metrics
from mlens.gate import check_gate


def _m(name: str, ndcg: float) -> Metrics:
    return Metrics(model=name, k=10, recall_at_k=ndcg + 0.1, ndcg_at_k=ndcg, n_test_users=900)


def test_gate_passes_with_clear_lift() -> None:
    results = [_m("popularity", 0.10), _m("item-cf", 0.30), _m("mf-svd", 0.28)]
    passed, reasons = check_gate(results)
    assert passed, reasons


def test_gate_fails_without_lift() -> None:
    results = [_m("popularity", 0.20), _m("item-cf", 0.22)]
    passed, reasons = check_gate(results)
    assert not passed
    assert reasons  # explains why it failed


def test_gate_fails_without_baseline() -> None:
    results = [_m("item-cf", 0.30)]
    passed, _ = check_gate(results)
    assert not passed
