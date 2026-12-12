"""Top-K serving helper: seen-exclusion, ordering and deterministic ties."""

from __future__ import annotations

import numpy as np

from mlens.recommend import top_k


def test_excludes_seen_and_orders_by_score() -> None:
    scores = np.array([0.5, 0.9, 0.9, 0.1, 0.3])
    seen = np.array([1], dtype=np.int64)
    out = top_k(scores, seen, k=2)
    assert out.tolist() == [2, 0]  # item 1 (0.9) is seen; next best are 2 then 0


def test_ties_break_by_lower_index() -> None:
    scores = np.array([0.9, 0.9, 0.1])
    seen = np.array([], dtype=np.int64)
    out = top_k(scores, seen, k=2)
    assert out.tolist() == [0, 1]


def test_k_capped_at_available_items() -> None:
    scores = np.array([0.4, 0.2])
    seen = np.array([0], dtype=np.int64)
    out = top_k(scores, seen, k=10)
    assert out.tolist() == [1]  # only one unseen item exists
