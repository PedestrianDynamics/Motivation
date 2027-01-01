"""EVP with one value for all agents, and more seeds for every arm. Tenth
amendment of revision/croma_replica_plan.md.

Runs all arms on the eight CROMA runs at their selected points with SEEDS.
PVE_UNIFORM runs at the point of EVP and, if its own fit selects another
one (--uniform-point), at that point too. Writes runs.csv (every replica)
means.csv (mean over seeds with a 95 % t interval) and selected_<mode>.csv
in the layout of croma_anchor_fit.py for croma_results_table.py.

  python scripts/croma_value_ablation.py --uniform-point 1.3 1.2 0.1
"""

from __future__ import annotations

import argparse
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import croma_anchor_fit as fit
import croma_other_runs as other

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(101, 111)
CONDITION = {**{r: c for c, runs in fit.RUNS.items() for r in runs}, **other.RUNS}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--uniform-point", type=float, nargs=3, default=(2.0, 1.2, 0.1),
                        metavar=("BUFFER", "SPEED", "STRENGTH"), help="Point selected by the fit of PVE_UNIFORM.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "build" / "croma_value_ablation")
    return parser.parse_args()


def arms(uniform_point: tuple) -> list[tuple[str, dict]]:
    """(mode, point per condition) of every arm."""
    points = [(mode, {c: other.POINTS[mode, c] for c in fit.RUNS}) for mode in other.MODES]
    uniform = dict.fromkeys([other.POINTS["PVE", "nM"], uniform_point])
    return points + [("PVE_UNIFORM", dict.fromkeys(fit.RUNS, p)) for p in uniform]


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds and half width of its 95 % t interval, per run, arm and point."""
    groups = table[table["status"] == "ok"].groupby(["run", "mode", "buffer", "speed", "strength"])[fit.MEASURES]
    n = groups.count()
    half = groups.std() / np.sqrt(n) * stats.t.ppf(0.975, n - 1)
    return groups.mean().join(half, rsuffix="_ci")


def write_selected(means: pd.DataFrame, mode: str, points: dict, output_dir: Path) -> None:
    """Means of one arm at its own selected points."""
    rows = [{"mode": mode, "condition": c, "buffer": points[c][0], "speed": points[c][1],
             "strength": points[c][2], "run": run, **means.loc[(run, mode, *points[c]), fit.MEASURES]}
            for run, c in CONDITION.items()]
    pd.DataFrame(rows).to_csv(output_dir / f"selected_{mode}.csv", index=False)


def main() -> None:
    args = parse_args()
    jobs = [(mode, run, points[CONDITION[run]], seed, args.output_dir)
            for (mode, points), run, seed in itertools.product(arms(tuple(args.uniform_point)), CONDITION, SEEDS)]
    with ProcessPoolExecutor(args.workers) as pool:
        table = pd.DataFrame(list(pool.map(fit.replica, jobs)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "runs.csv", index=False)
    print(f"failed: {int((table['status'] != 'ok').sum())} of {len(table)}")
    means = summary(table)
    means.to_csv(args.output_dir / "means.csv")
    for mode, points in {m: p for m, p in arms(tuple(args.uniform_point))}.items():
        write_selected(means, mode, points, args.output_dir)
    print(means.round(2).to_string())


if __name__ == "__main__":
    main()
