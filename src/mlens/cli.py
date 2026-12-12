"""Command line: eval (with an optional gate check), recommend, and bench."""

from __future__ import annotations

import sys

import typer

from mlens.bench import measure_latency
from mlens.data import leave_one_out_split, load_ratings, load_titles
from mlens.evaluate import run_eval
from mlens.gate import check_gate
from mlens.models import MFRecommender, default_models
from mlens.recommend import top_k

app = typer.Typer(add_completion=False, help="Top-N movie recommender on MovieLens 100K.")


@app.command()
def eval(k: int = 10, check: bool = False) -> None:
    """Measure every model out-of-sample; with --check, enforce the gate."""
    results = run_eval(k=k)
    typer.echo(f"{'model':<18} {'Recall@' + str(k):>10} {'NDCG@' + str(k):>10} {'n_users':>8}")
    for m in results:
        typer.echo(f"{m.model:<18} {m.recall_at_k:>10.4f} {m.ndcg_at_k:>10.4f} {m.n_test_users:>8}")
    if check:
        passed, reasons = check_gate(results)
        if passed:
            typer.echo("GATE: PASS")
        else:
            typer.echo("GATE: FAIL")
            for r in reasons:
                typer.echo(f"  - {r}")
            sys.exit(1)


@app.command()
def recommend(user: int, k: int = 10) -> None:
    """Show the top-K recommendations for one user (0-based id)."""
    ratings = load_ratings()
    split = leave_one_out_split(ratings)
    titles = load_titles()
    model = MFRecommender()
    model.fit(split.train)
    scores = model.scores_matrix()
    train = split.train
    seen = train.indices[train.indptr[user] : train.indptr[user + 1]]
    for rank, item in enumerate(top_k(scores[user], seen, k), start=1):
        typer.echo(f"{rank:>2}. {titles.get(int(item), f'item {item}')}")


@app.command()
def bench(k: int = 10) -> None:
    """Report serving latency (p50/p95) for ranking one user's top-K."""
    lat = measure_latency(k=k)
    typer.echo(f"model={lat.model} k={lat.k} n={lat.n_requests}")
    typer.echo(f"p50={lat.p50_ms:.3f} ms  p95={lat.p95_ms:.3f} ms")


@app.command()
def models() -> None:
    """List the models compared in the eval."""
    for m in default_models():
        typer.echo(m.name)


if __name__ == "__main__":
    app()
