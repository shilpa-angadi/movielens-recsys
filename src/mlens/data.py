"""Load MovieLens 100K and build a leakage-free leave-one-out split.

MovieLens 100K (F. Maxwell Harper and Joseph A. Konstan, 2015, "The MovieLens
Datasets: History and Context", ACM TiiS) is a public research dataset of
100,000 ratings (1-5) from 943 users on 1,682 movies. It is downloaded on first
use from GroupLens and cached locally; it is not redistributed in this repo.
"""

from __future__ import annotations

import os
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix

DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
_EXPECTED_RATINGS = 100_000
_MIN_ZIP_BYTES = 4_000_000


def default_cache_dir() -> Path:
    """Directory the raw dataset is cached in (override with MLENS_DATA_DIR)."""
    return Path(os.environ.get("MLENS_DATA_DIR", "data"))


def ensure_dataset(cache_dir: Path | None = None) -> Path:
    """Download and extract ml-100k on first use; return the ml-100k directory."""
    cache_dir = cache_dir or default_cache_dir()
    ml_dir = cache_dir / "ml-100k"
    if (ml_dir / "u.data").exists():
        return ml_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "ml-100k.zip"
    if not zip_path.exists() or zip_path.stat().st_size < _MIN_ZIP_BYTES:
        urllib.request.urlretrieve(DATA_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(cache_dir)
    if not (ml_dir / "u.data").exists():
        msg = f"u.data not found after extracting {zip_path}"
        raise FileNotFoundError(msg)
    return ml_dir


@dataclass(frozen=True)
class Ratings:
    """Interaction log with 0-based contiguous user and item indices."""

    user: npt.NDArray[np.int64]
    item: npt.NDArray[np.int64]
    rating: npt.NDArray[np.float64]
    timestamp: npt.NDArray[np.int64]
    n_users: int
    n_items: int

    def __len__(self) -> int:
        return int(self.user.shape[0])


def load_ratings(cache_dir: Path | None = None) -> Ratings:
    """Parse u.data into a Ratings log (raw 1-based ids mapped to 0-based)."""
    ml_dir = ensure_dataset(cache_dir)
    raw = np.loadtxt(ml_dir / "u.data", dtype=np.int64)
    if raw.shape[0] != _EXPECTED_RATINGS:
        msg = f"expected {_EXPECTED_RATINGS} ratings, parsed {raw.shape[0]}"
        raise ValueError(msg)
    user = raw[:, 0] - 1
    item = raw[:, 1] - 1
    rating = raw[:, 2].astype(np.float64)
    timestamp = raw[:, 3]
    return Ratings(
        user=user,
        item=item,
        rating=rating,
        timestamp=timestamp,
        n_users=int(user.max()) + 1,
        n_items=int(item.max()) + 1,
    )


def load_titles(cache_dir: Path | None = None) -> dict[int, str]:
    """Map 0-based item index to movie title from u.item."""
    ml_dir = ensure_dataset(cache_dir)
    titles: dict[int, str] = {}
    with (ml_dir / "u.item").open(encoding="latin-1") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("|")
            if len(parts) >= 2:
                titles[int(parts[0]) - 1] = parts[1]
    return titles


@dataclass(frozen=True)
class LeaveOneOut:
    """A leave-one-out split: train interactions plus one held-out item per test user."""

    train: csr_matrix  # (n_users, n_items) binary implicit matrix
    test_items: dict[int, int]  # user index -> held-out item index (not in train)
    n_users: int
    n_items: int


def leave_one_out_split(
    ratings: Ratings,
    *,
    positive_threshold: float = 4.0,
    min_positives: int = 5,
) -> LeaveOneOut:
    """Hold out each eligible user's most recent liked item (no future leakage).

    A "liked" interaction is a rating >= positive_threshold. A user is eligible for
    the test set when they have at least min_positives likes; their single latest
    like (by timestamp, item index as a deterministic tie-break) is held out and
    removed from training. Every other like, for every user, stays in training.
    """
    keep = ratings.rating >= positive_threshold
    user = ratings.user[keep]
    item = ratings.item[keep]
    ts = ratings.timestamp[keep]

    # Per user, find the index of the latest like (ts, then item, as tie-breaks).
    order = np.lexsort((item, ts, user))
    user_s, item_s = user[order], item[order]
    # Last row of each user block is that user's most recent like.
    last_of_user = np.r_[np.flatnonzero(user_s[1:] != user_s[:-1]), user_s.shape[0] - 1]
    counts = np.bincount(user_s, minlength=ratings.n_users)

    test_items: dict[int, int] = {}
    held_mask = np.zeros(user_s.shape[0], dtype=bool)
    for pos in last_of_user:
        u = int(user_s[pos])
        if counts[u] >= min_positives:
            test_items[u] = int(item_s[pos])
            held_mask[pos] = True

    train_rows = user_s[~held_mask]
    train_cols = item_s[~held_mask]
    data = np.ones(train_rows.shape[0], dtype=np.float64)
    train = csr_matrix(
        (data, (train_rows, train_cols)),
        shape=(ratings.n_users, ratings.n_items),
    )
    train.data[:] = 1.0  # binary: collapse any accidental duplicates
    return LeaveOneOut(
        train=train,
        test_items=test_items,
        n_users=ratings.n_users,
        n_items=ratings.n_items,
    )
