"""Ranking metrics: rank computation and Recall@K / NDCG@K on known cases."""

from __future__ import annotations

import numpy as np

from mlens.evaluate import _rank_of_held_out, evaluate


class _StubModel:
    """A recommender whose score matrix is supplied directly."""

    name = "stub"

    def __init__(self, scores: np.ndarray) -> None:
        self._scores = scores

    def fit(self, train) -> None:
        return None

    def scores_matrix(self) -> np.ndarray:
        return self._scores


def test_rank_counts_only_unseen_higher_items() -> None:
    scores = np.array([0.5, 0.9, 0.2, 0.3])
    assert _rank_of_held_out(scores, np.array([], dtype=np.int64), target=0) == 1  # 0.9 beats it
    # once the 0.9 item is marked seen, the target is top-ranked
    assert _rank_of_held_out(scores, np.array([1], dtype=np.int64), target=0) == 0


def test_perfect_model_scores_one(tiny_split) -> None:
    scores = np.zeros((4, 5))
    scores[0, 1] = 10.0  # user 0's held-out item ranked top among unseen
    scores[2, 1] = 10.0  # user 2's held-out item ranked top
    metrics = evaluate(_StubModel(scores), tiny_split, k=1)
    assert metrics.recall_at_k == 1.0
    assert metrics.ndcg_at_k == 1.0
    assert metrics.n_test_users == 2


def test_second_place_gives_expected_ndcg(tiny_split) -> None:
    scores = np.zeros((4, 5))
    scores[0, 3], scores[0, 1], scores[0, 4] = 20.0, 10.0, 5.0  # held-out item 1 is 2nd
    scores[2, 0], scores[2, 1], scores[2, 2] = 20.0, 10.0, 5.0
    m1 = evaluate(_StubModel(scores), tiny_split, k=1)
    m2 = evaluate(_StubModel(scores), tiny_split, k=2)
    assert m1.recall_at_k == 0.0  # not in top 1
    assert m2.recall_at_k == 1.0  # in top 2
    assert abs(m2.ndcg_at_k - 1.0 / np.log2(3.0)) < 1e-9
