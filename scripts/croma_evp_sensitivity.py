"""How sensitive are the CroMa replica measures to the unfitted EVP parameters?

Diagnostic, not a fit. Starting from the point selected in the low-anchor
fit (low anchors: buffer 1.0 m, desired speed 1.2 m/s, strength 0.1), one
EVP parameter is changed at a time, for the PVE model in all four runs:
  expectancy range w  (reference 10 m):  5, 15
  payoff steepness k_P (reference 14):    7, 28
  payoff inflection q_0 (reference 0.4):  0.2, 0.6
The floor epsilon and the value scale alpha are constants in src/ and are
not varied. The reference runs are taken from build/croma_anchor_fit.

  python scripts/croma_evp_sensitivity.py
"""

from __future__ import annotations

import argparse
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import croma_anchor_fit as fit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POINT = (1.0, 1.2, 0.1)
FACTORS = [("--width", [5.0, 15.0]), ("--payoff-k", [7.0, 28.0]), ("--payoff-q0", [0.2, 0.6])]
RUNS = [run for runs in fit.RUNS.values() for run in runs]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "build" / "croma_evp_sensitivity")
    return parser.parse_args()


def replica(job: tuple) -> dict:
    """Run fit.replica with one extra parameter override."""
    run, seed, flag, level, out_dir = job
    sub = out_dir / f"{flag.strip('-')}_{level}"
    sub.mkdir(parents=True, exist_ok=True)
    original = fit.point_args
    fit.point_args = lambda *p: [*original(*p), flag, str(level)]
    try:
        row = fit.replica(("PVE", run, POINT, seed, sub))
    finally:
        fit.point_args = original
    return {**row, "factor": flag.strip("-"), "level": level}


def main() -> None:
    args = parse_args()
    jobs = [(run, seed, flag, level, args.output_dir)
            for flag, levels in FACTORS
            for level, run, seed in itertools.product(levels, RUNS, fit.SEEDS)]
    with ProcessPoolExecutor(args.workers) as pool:
        table = pd.DataFrame(list(pool.map(replica, jobs)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "sensitivity.csv", index=False)
    print(f"failed: {int((table['status'] != 'ok').sum())} of {len(table)}")
    print(table.groupby(["factor", "level", "run"])[fit.MEASURES].mean().round(2).to_string())


if __name__ == "__main__":
    main()
