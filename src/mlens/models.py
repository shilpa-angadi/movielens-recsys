"""Recommenders: a non-personalised baseline and two personalised models.

Each model exposes the same interface: ``fit`` on the binary training matrix,
then ``scores_matrix`` returning a dense (n_users, n_items) score array. The
evaluator ranks each row, excluding items already seen in training.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

Scores = npt.NDArray[np.float64]


@runtime_checkable
class Recommender(Protocol):
    """A model that scores every item for every user."""

    name: str

    def fit(self, train: csr_matrix) -> None: ...

    def scores_matrix(self) -> Scores: ...


class PopularityRecommender:
    """Non-personalised baseline: rank by how many users liked each item."""

    name = "popularity"

    def __init__(self) -> None:
        self._scores: Scores | None = None

    def fit(self, train: csr_matrix) -> None:
        pop = np.asarray(train.sum(axis=0)).ravel().astype(np.float64)
        self._scores = np.tile(pop, (train.shape[0], 1))

    def scores_matrix(self) -> Scores:
        if self._scores is None:
            raise RuntimeError("fit() must be called before scores_matrix()")
        return self._scores


class ItemCFRecommender:
    """Item-item collaborative filtering with cosine similarity and top-k neighbours."""

    def __init__(self, *, k_neighbors: int = 50) -> None:
        self.name = f"item-cf(k={k_neighbors})"
        self.k_neighbors = k_neighbors
        self._scores: Scores | None = None

    def fit(self, train: csr_matrix) -> None:
        # Cosine similarity between item columns = normalise columns, then Gram matrix.
        x = train.astype(np.float64).tocsc()
        norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=0)).ravel())
        norms[norms == 0.0] = 1.0
        xn = x.multiply(1.0 / norms).tocsr()  # columns are unit-norm item vectors
        sim = (xn.T @ xn).toarray()  # (n_items, n_items), diagonal = 1 for seen items
        np.fill_diagonal(sim, 0.0)
        self._keep_top_k(sim)
        # score(user, j) = sum over items i the user liked of sim(i, j)
        self._scores = (train @ sim).astype(np.float64)

    def _keep_top_k(self, sim: Scores) -> None:
        k = self.k_neighbors
        if k >= sim.shape[1]:
            return
        # For each row, zero every entry outside its k largest neighbours.
        cut = np.partition(sim, -k, axis=1)[:, -k][:, None]
        sim[sim < cut] = 0.0

    def scores_matrix(self) -> Scores:
        if self._scores is None:
            raise RuntimeError("fit() must be called before scores_matrix()")
        return self._scores


class MFRecommender:
    """Matrix factorisation via truncated SVD of the implicit matrix."""

    def __init__(self, *, n_components: int = 64, seed: int = 0) -> None:
        self.name = f"mf-svd(d={n_components})"
        self.n_components = n_components
        self.seed = seed
        self._scores: Scores | None = None

    def fit(self, train: csr_matrix) -> None:
        n_comp = min(self.n_components, min(train.shape) - 1)
        svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
        user_factors = svd.fit_transform(train.astype(np.float64))  # (n_users, d)
        self._scores = (user_factors @ svd.components_).astype(np.float64)

    def scores_matrix(self) -> Scores:
        if self._scores is None:
            raise RuntimeError("fit() must be called before scores_matrix()")
        return self._scores


def default_models() -> list[Recommender]:
    """The models compared in the eval, baseline first."""
    return [PopularityRecommender(), ItemCFRecommender(), MFRecommender()]
