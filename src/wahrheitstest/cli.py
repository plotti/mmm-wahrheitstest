"""Run every experiment and build the page.

    uv run wahrheitstest            # all studies (~1-2 min with 8 cores) + docs/index.html
    uv run wahrheitstest --site     # only rebuild the page from results/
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--site", action="store_true", help="only rebuild docs/index.html")
    a = ap.parse_args()
    if not a.site:
        run_studies(a.seeds, a.jobs)
    from .site import build
    print("Seite:", build(RESULTS, Path("docs/index.html"), a.seeds))


if __name__ == "__main__":
    main()
