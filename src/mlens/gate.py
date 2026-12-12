"""The eval gate: a personalised model must clearly beat the popularity baseline.

Thresholds are set a priori and below the measured values, so the gate protects
against regression without being tuned to pass. A change that drops ranking
quality below these floors fails CI.
"""

from __future__ import annotations

from dataclasses import dataclass

from mlens.evaluate import Metrics

POPULARITY = "popularity"


@dataclass(frozen=True)
class GateThresholds:
    # Floors set below the measured full-ranking values (best NDCG@10 ~0.050,
    # lift ~1.71x over popularity). Full-ranking metrics are much lower than the
    # sampled-negative protocol common in the literature; these guard against
    # regression without being tuned to the test set.
    min_best_ndcg_at_10: float = 0.040
    min_lift_over_popularity: float = 1.40  # best_ndcg >= this * popularity_ndcg


DEFAULT_GATE = GateThresholds()


def check_gate(results: list[Metrics], gate: GateThresholds = DEFAULT_GATE) -> tuple[bool, list[str]]:
    """Return (passed, reasons). Every failing condition is reported."""
    pop = next((m for m in results if m.model == POPULARITY), None)
    personalised = [m for m in results if m.model != POPULARITY]
    reasons: list[str] = []
    if pop is None:
        return False, ["no popularity baseline in results"]
    if not personalised:
        return False, ["no personalised model in results"]
    best = max(personalised, key=lambda m: m.ndcg_at_k)

    if best.ndcg_at_k < gate.min_best_ndcg_at_10:
        reasons.append(f"best NDCG@{best.k} {best.ndcg_at_k:.4f} < floor {gate.min_best_ndcg_at_10}")
    lift = best.ndcg_at_k / pop.ndcg_at_k if pop.ndcg_at_k > 0 else float("inf")
    if lift < gate.min_lift_over_popularity:
        reasons.append(f"lift over popularity {lift:.2f}x < floor {gate.min_lift_over_popularity}x")

    return (not reasons), reasons
