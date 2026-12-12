# Results — MovieLens 100K, leave-one-out, full ranking

**Dataset:** real MovieLens 100K (943 users, 1,682 movies, 100,000 ratings), downloaded from
GroupLens. A rating ≥ 4 is a positive interaction.
**Split:** per user with ≥ 5 likes, hold out the single most recent like (by timestamp).
938 users are eligible → 938 test interactions.
**Metric:** for each test user, rank every *unseen* item and locate the held-out item.
Recall@K is the hit rate (one held-out item per user); NDCG@K rewards position. Ties broken
by item index. **All numbers are out-of-sample.** Measured with `uv run mlens eval --k 10`;
deterministic across runs (verified identical).

| model          | Recall@10 | NDCG@10 | n_users |
|----------------|-----------|---------|---------|
| popularity     | 0.0586    | 0.0290  | 938     |
| item-cf (k=50) | 0.0832    | 0.0426  | 938     |
| mf-svd (d=64)  | **0.0981**| **0.0497** | 938  |

**Lift of the best model (mf-svd) over the popularity baseline:** 1.71× on NDCG@10,
1.67× on Recall@10.

## Why these numbers look low next to published MovieLens results

Many papers rank the held-out item against ~100 randomly sampled negatives and report
Recall@10 / NDCG@10 of 0.3–0.6. That protocol is far easier. Here every model ranks the
held-out item against **all** ~1,682 items the user has not seen — the realistic serving
task — so absolute scores are much lower. The honest comparison is therefore *relative*:
personalisation still gives a clear, measured lift over popularity under the hard protocol.

## Eval gate

`mlens eval --check` fails CI unless the best personalised model clears NDCG@10 ≥ 0.040 and
beats popularity by ≥ 1.40×. Floors are set below the measured values (0.0497, 1.71×) to
catch regressions without being tuned to the test set. Current status: **PASS**.

## What did not work

- **MF-SVD on the raw binary matrix is only a middling winner.** It edges out item-CF
  (0.0497 vs 0.0426 NDCG@10) but neither is dramatic — implicit SVD underweights rare
  co-occurrences. A weighted (BM25/TF-IDF) matrix or an ALS/BPR objective is the obvious
  next step; it was not added because choosing it *because it scored better here* would be
  tuning on the test set.
- **Higher SVD rank is not free.** Very high ranks re-introduce popularity bias (the top
  singular directions track overall frequency), so rank is fixed a priori, not swept.

## Cost and latency

No external model API is called. Fitting is offline. At serve time each request ranks one
user's unseen items from a precomputed score matrix.

| step | p50 | p95 | n |
|------|-----|-----|---|
| rank one user's top-10 | 0.019 ms | 0.023 ms | 4,690 |

Measured with `uv run mlens bench --k 10` on the mf-svd model.
