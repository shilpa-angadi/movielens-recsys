"""Turn a score row into a ranked top-K list, excluding items already seen."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def top_k(scores_row: npt.NDArray[np.float64], seen: npt.NDArray[np.int64], k: int) -> npt.NDArray[np.int64]:
    """Return the indices of the k highest-scoring unseen items, best first.

    Seen items are removed from contention. Ties are broken by lower item index,
    matching the evaluation protocol so the served list and the metrics agree.
    """
    n = scores_row.shape[0]
    candidate = np.ones(n, dtype=bool)
    candidate[seen] = False
    cand_idx = np.flatnonzero(candidate)
    k = min(k, cand_idx.shape[0])
    if k == 0:
        return np.empty(0, dtype=np.int64)
    cand_scores = scores_row[cand_idx].astype(np.float64)
    # top-k among unseen items, then order by (-score, index) for deterministic ties.
    part = np.argpartition(cand_scores, -k)[-k:]
    sel = cand_idx[part]
    order = np.lexsort((sel, -scores_row[sel]))
    return sel[order].astype(np.int64)
