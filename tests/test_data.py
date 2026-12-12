"""The leave-one-out split holds out the latest like and never leaks it into train."""

from __future__ import annotations

import numpy as np

from mlens.data import Ratings, leave_one_out_split


def _ratings() -> Ratings:
    # user 0: five likes (items 0-4, increasing time) and one low rating (item 5)
    # user 1: three likes only (below the min-positives threshold)
    user = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int64)
    item = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2], dtype=np.int64)
    rating = np.array([5, 5, 5, 5, 5, 2, 5, 5, 5], dtype=np.float64)
    ts = np.array([1, 2, 3, 4, 5, 6, 1, 2, 3], dtype=np.int64)
    return Ratings(user=user, item=item, rating=rating, timestamp=ts, n_users=2, n_items=6)


def test_holds_out_latest_like_for_eligible_user() -> None:
    split = leave_one_out_split(_ratings(), positive_threshold=4.0, min_positives=5)
    # user 0 has 5 likes -> eligible; its latest like is item 4 (timestamp 5)
    assert split.test_items == {0: 4}
    # user 1 has only 3 likes -> not eligible for the test set
    assert 1 not in split.test_items


def test_no_leakage_held_out_item_absent_from_train() -> None:
    split = leave_one_out_split(_ratings(), positive_threshold=4.0, min_positives=5)
    train = split.train.toarray()
    assert train[0, 4] == 0.0  # held-out item not in training
    assert train[0, 0] == 1.0 and train[0, 3] == 1.0  # other likes retained
    assert train[0, 5] == 0.0  # the low rating is not a positive interaction
    # user 1's likes stay in training even though it is not a test user
    assert train[1, 0] == 1.0 and train[1, 2] == 1.0


def test_training_matrix_is_binary() -> None:
    split = leave_one_out_split(_ratings(), positive_threshold=4.0, min_positives=5)
    assert set(np.unique(split.train.data).tolist()) <= {1.0}
