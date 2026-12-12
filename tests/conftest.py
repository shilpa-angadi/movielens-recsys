"""Tiny deterministic fixtures so unit tests run offline, without the dataset."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from mlens.data import LeaveOneOut


@pytest.fixture
def tiny_split() -> LeaveOneOut:
    """Four users, five items. Users 0/1 like item 0-ish; users 2/3 like item 3-ish.

    Held-out items are chosen so a personalised model should rank them above a
    popularity model: user 0's held-out item (1) is co-liked with item 0 by user 1,
    while popularity favours items liked by many users.
    """
    # training interactions (user, item)
    rows = [0, 0, 1, 1, 2, 2, 3, 3]
    cols = [0, 2, 0, 2, 3, 4, 3, 4]
    data = np.ones(len(rows), dtype=np.float64)
    train = csr_matrix((data, (rows, cols)), shape=(4, 5))
    # held-out: user 0 -> item 1 (unseen), user 2 -> item 1 as well (unseen)
    test_items = {0: 1, 2: 1}
    return LeaveOneOut(train=train, test_items=test_items, n_users=4, n_items=5)
