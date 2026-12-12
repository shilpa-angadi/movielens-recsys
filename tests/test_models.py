"""Models fit and score with the right shape and semantics on a tiny split."""

from __future__ import annotations

import numpy as np

from mlens.models import ItemCFRecommender, MFRecommender, PopularityRecommender


def test_popularity_same_row_for_every_user(tiny_split) -> None:
    model = PopularityRecommender()
    model.fit(tiny_split.train)
    scores = model.scores_matrix()
    assert scores.shape == (tiny_split.n_users, tiny_split.n_items)
    # popularity is non-personalised: every user gets the same score row
    assert np.allclose(scores[0], scores[1])
    # item 0 and item 3/4 each liked by two users; item 1 by none
    assert scores[0][1] == 0.0


def test_item_cf_personalises(tiny_split) -> None:
    model = ItemCFRecommender(k_neighbors=4)
    model.fit(tiny_split.train)
    scores = model.scores_matrix()
    assert scores.shape == (tiny_split.n_users, tiny_split.n_items)
    # users 0 and 1 share their liked items, so their score rows should match
    assert np.allclose(scores[0], scores[1])
    # users 0 and 2 like disjoint items, so their rows should differ
    assert not np.allclose(scores[0], scores[2])


def test_mf_runs_and_is_deterministic(tiny_split) -> None:
    a = MFRecommender(n_components=2, seed=0)
    a.fit(tiny_split.train)
    b = MFRecommender(n_components=2, seed=0)
    b.fit(tiny_split.train)
    assert a.scores_matrix().shape == (tiny_split.n_users, tiny_split.n_items)
    assert np.allclose(a.scores_matrix(), b.scores_matrix())
