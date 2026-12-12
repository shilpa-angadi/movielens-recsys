"""Out-of-sample ranking metrics for the leave-one-out split.

For each test user we rank every item the user has NOT seen in training and ask
where the single held-out item lands. Recall@K (hit rate, since there is one
held-out item per user) is the share of users whose held-out item is in the top
K. NDCG@K additionally rewards a higher position. Ties are broken by item index,
deterministically and without optimism, so the numbers are reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mlens.data import LeaveOneOut, leave_one_out_split, load_ratings
from mlens.models import Recommender, default_models


@dataclass(frozen=True)
class Metrics:
    model: str
    k: int
    recall_at_k: float
    ndcg_at_k: float
    n_test_users: int


def _rank_of_held_out(scores_row: np.ndarray, seen: np.ndarray, target: int) -> int:
    """0-based rank of ``target`` among items not in ``seen`` (deterministic ties)."""
    candidate = np.ones(scores_row.shape[0], dtype=bool)
    candidate[seen] = False
    st = scores_row[target]
    greater = candidate & (scores_row > st)
    idx = np.arange(scores_row.shape[0])
    equal_before = candidate & (scores_row == st) & (idx < target)
    return int(greater.sum() + equal_before.sum())


def evaluate(model: Recommender, split: LeaveOneOut, *, k: int = 10) -> Metrics:
    scores = model.scores_matrix()
    train = split.train
    recall = 0.0
    ndcg = 0.0
    for user, target in split.test_items.items():
        seen = train.indices[train.indptr[user] : train.indptr[user + 1]]
        rank = _rank_of_held_out(scores[user], seen, target)
        if rank < k:
            recall += 1.0
            ndcg += 1.0 / np.log2(rank + 2.0)
    n = len(split.test_items)
    return Metrics(
        model=model.name,
        k=k,
        recall_at_k=recall / n,
        ndcg_at_k=ndcg / n,
        n_test_users=n,
    )


def run_eval(cache_dir: str | None = None, *, k: int = 10) -> list[Metrics]:
    """Load real MovieLens 100K, split, fit every default model, measure."""
    from pathlib import Path

    ratings = load_ratings(Path(cache_dir) if cache_dir else None)
    split = leave_one_out_split(ratings)
    results: list[Metrics] = []
    for model in default_models():
        model.fit(split.train)
        results.append(evaluate(model, split, k=k))
    return results
