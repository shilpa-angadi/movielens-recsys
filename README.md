# movielens-recsys

[![CI](https://github.com/shilpa-angadi/movielens-recsys/actions/workflows/ci.yml/badge.svg)](https://github.com/shilpa-angadi/movielens-recsys/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A top-N movie recommender on the **real MovieLens 100K** dataset, built baseline-first
and measured out-of-sample. A non-personalised popularity baseline comes first; two
personalised models (item-item collaborative filtering and truncated-SVD matrix
factorisation) have to beat it on a held-out ranking test, or CI fails.

## Demo

<img src="assets/demo.svg" alt="movielens-recsys demo" width="720">

```console
$ uv run mlens recommend 0 --k 10
 1. Close Shave, A (1995)
 2. Hamlet (1996)
 3. Like Water For Chocolate (Como agua para chocolate) (1992)
 4. Rear Window (1954)
 5. Abyss, The (1989)
 6. M*A*S*H (1970)
 7. Killing Fields, The (1984)
 8. City of Lost Children, The (1995)
 9. In the Name of the Father (1993)
10. Rosencrantz and Guildenstern Are Dead (1990)
```

Top-10 titles for user 0 from the matrix-factorisation model, trained on real MovieLens 100K.


## The data

MovieLens 100K (Harper & Konstan, 2015) — 100,000 ratings (1-5) from 943 users on 1,682
movies, a public research dataset. It is **downloaded on first use** from GroupLens and
cached under `data/`; it is not redistributed here. A rating of 4 or 5 is treated as a
positive ("liked") interaction.

## Evaluation protocol (no leakage)

- **Leave-one-out, temporal.** For every user with at least 5 likes, the single **most
  recent** like (by timestamp) is held out; everything else stays in training. The model
  never sees the held-out interaction or anything after it.
- **Full-ranking metrics.** For each test user we rank every item they have *not* seen in
  training and find where the held-out item lands. **Recall@K** (hit rate, one held-out
  item per user) is the share of users whose held-out item is in the top K; **NDCG@K**
  additionally rewards a higher position. Ties are broken by item index — deterministic
  and without optimism — so the numbers reproduce exactly.

## Results

Held-out leave-one-out test, K=10. Numbers are **out-of-sample** and come from
`uv run mlens eval`. (See the measured table in [`evals/results.md`](evals/results.md).)

| model          | Recall@10 | NDCG@10 | n_users |
|----------------|-----------|---------|---------|
| popularity     | 0.0586    | 0.0290  | 938     |
| item-cf (k=50) | 0.0832    | 0.0426  | 938     |
| mf-svd (d=64)  | **0.0981**| **0.0497** | 938  |

The best model (matrix factorisation) beats the popularity baseline by **1.71× on NDCG@10**
and 1.67× on Recall@10. These absolute numbers are low on purpose: ranking against **all**
unseen items is much harder than the sampled-negative protocol behind most published
MovieLens scores (see [`evals/results.md`](evals/results.md) for why). Serving a top-10 for
one user takes **p50 0.019 ms / p95 0.023 ms**.

The eval gate requires a personalised model to clear an absolute NDCG@10 floor and beat the
popularity baseline by a fixed multiple; the floors are set below the measured values so the
gate guards against regression without being tuned to pass.

## Run it

A fresh clone needs no API keys; the dataset downloads itself on first run.

```bash
uv sync
uv run mlens eval --k 10            # measure every model out-of-sample
uv run mlens eval --k 10 --check    # the CI gate: fail if the models regress
uv run mlens recommend 0 --k 10     # top-10 titles for user 0 (0-based id)
uv run mlens bench --k 10           # serving latency p50/p95
```

## What did not work / honest notes

- **Popularity is a real baseline, not a strawman.** On this protocol it already puts a
  double-digit share of held-out items in the top 10; the personalised models are measured
  as a *lift over it*, not against zero.
- **SVD rank matters.** Too few components underfits; too many re-introduce popularity bias.
  The shipped rank is fixed a priori (not tuned on the test set).
- **Static, implicit-only.** Ratings are binarised to likes; rating magnitude, timestamps
  (beyond the split) and movie metadata are deliberately unused in the models. They are the
  obvious next levers and are left as stated scope, not quietly folded in.

## Cost and latency

No model API is called — this is a local model. Fitting is offline; at serve time each
request ranks one user's unseen items from a precomputed score matrix. Measured p50/p95 for
that per-request step are in [`evals/results.md`](evals/results.md).

## Attribution

MovieLens data © GroupLens Research, University of Minnesota. F. Maxwell Harper and Joseph
A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM TiiS 5, 4.
