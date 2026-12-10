"""Run every experiment and build the page.

    uv run wahrheitstest            # all studies (~1-2 min with 8 cores) + docs/index.html
    uv run wahrheitstest --site     # only rebuild the page from results/
    uv run --extra pymc wahrheitstest --models   # msmp (old and fixed) against pymc-marketing (~30 min)
    uv run wahrheitstest --models msmp,msmp_v3   # only the msmp variants, pymc runs are kept
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pandas as pd

from . import experiments as X

RESULTS = Path("results")


def run_studies(seeds: int, n_jobs: int) -> None:
    RESULTS.mkdir(exist_ok=True)
    for name, fn in [("design_study", lambda: X.design_study(seeds, n_jobs)),
                     ("rollout", lambda: X.rollout_study(seeds, n_jobs=n_jobs)),
                     ("roas", lambda: X.roas_study(seeds, n_jobs)),
                     ("small", lambda: X.small_study(seeds=seeds, n_jobs=n_jobs))]:
        t0 = time.time()
        df = fn()
        df.to_csv(RESULTS / f"{name}.csv", index=False)
        print(f"{name:13s} {len(df):4d} Zeilen  {time.time() - t0:5.1f}s")


def run_models(seeds: int, n_jobs: int, models: list[str]) -> None:
    """Compare the models on the core plans; runs of models not given are kept from earlier results."""
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    raw = X.compare_runs(seeds, n_jobs, models)
    curves = raw[raw.seed == 0][["plan", "model", "channel", "curve_true", "curve_est"]]
    raw = raw.drop(columns=["curve_true", "curve_est"])
    runs_f, curves_f = RESULTS / "model_compare_runs.csv", RESULTS / "model_compare_curves.json"
    if runs_f.exists():
        old = pd.read_csv(runs_f)
        raw = pd.concat([old[~old.model.isin(models)], raw], ignore_index=True)
    if curves_f.exists():
        old = pd.read_json(curves_f, orient="records")
        curves = pd.concat([old[~old.model.isin(models)], curves], ignore_index=True)
    summary = X.summarize_runs(raw)
    summary.to_csv(RESULTS / "model_compare.csv", index=False)
    raw.to_csv(runs_f, index=False)
    curves.to_json(curves_f, orient="records")
    print(f"model_compare {len(summary):4d} Zeilen  {time.time() - t0:5.1f}s")
    print(summary[["label", "model", "err", "sign", "false_sure", "flights_err", "r2"]].round(1).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--site", action="store_true", help="only rebuild docs/index.html")
    ap.add_argument("--models", nargs="?", const=",".join(X.MODELS), default=None,
                    help="only the model comparison, e.g. msmp,msmp_v3,pymc (pymc needs --extra pymc)")
    ap.add_argument("--model-seeds", type=int, default=20)
    a = ap.parse_args()
    if a.models:
        run_models(a.model_seeds, a.jobs, a.models.split(","))
        return
    if not a.site:
        run_studies(a.seeds, a.jobs)
    from .site import build
    print("Seite:", build(RESULTS, Path("docs/index.html"), a.seeds))


if __name__ == "__main__":
    main()
