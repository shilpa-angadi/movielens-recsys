"""Serving-latency benchmark: time to rank one user's top-K from a fitted model.

Fitting is offline. At serve time the model holds a precomputed score matrix and
each request ranks one user's unseen items. This measures that per-request cost.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from mlens.data import leave_one_out_split, load_ratings
from mlens.models import MFRecommender
from mlens.recommend import top_k


@dataclass(frozen=True)
class Latency:
    model: str
    k: int
    n_requests: int
    p50_ms: float
    p95_ms: float


def measure_latency(*, k: int = 10, repeats: int = 5) -> Latency:
    ratings = load_ratings()
    split = leave_one_out_split(ratings)
    model = MFRecommender()
    model.fit(split.train)
    scores = model.scores_matrix()
    train = split.train

    users = list(split.test_items)
    samples: list[float] = []
    for _ in range(repeats):
        for user in users:
            seen = train.indices[train.indptr[user] : train.indptr[user + 1]]
            start = time.perf_counter()
            top_k(scores[user], seen, k)
            samples.append((time.perf_counter() - start) * 1000.0)

    arr = np.array(samples)
    return Latency(
        model=model.name,
        k=k,
        n_requests=arr.shape[0],
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
    )
