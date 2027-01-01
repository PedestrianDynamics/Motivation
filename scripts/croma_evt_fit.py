"""Fit the expectancy and payoff parameters of EVP on CROMA. Eleventh
amendment of revision/croma_replica_plan.md.

Differential evolution over w, epsilon, alpha, k_P and q_0 on the runs of
fit.RUNS with seed 101 and the score of croma_anchor_fit.py. The best
points are repeated with three seeds, and the best of them runs on all
eight CROMA runs with ten seeds, also with equal values. The fixed-value
arm has only alpha, which is scanned. Trajectories of the search are deleted after measuring.

Output: search.csv, top.csv, value_scan.csv, final.csv, means.csv.

  python scripts/croma_evt_fit.py --output-dir build/croma_evt_fit
"""

from __future__ import annotations

import argparse
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

sys.path.insert(0, str(Path(__file__).resolve().parent))
import croma_anchor_fit as fit
import croma_other_runs as other
import croma_value_ablation as ablation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POINT = other.POINTS["PVE", "nM"]
# search range; all but q_0 on a logarithmic scale
BOUNDS = {"width": (4.0, 20.0), "expectancy-floor": (0.02, 0.4), "value-scale": (3.0, 9.0),
          "payoff-k": (3.0, 30.0), "payoff-q0": (0.1, 0.9)}
LINEAR = "payoff-q0"
POPULATION = 32
GENERATIONS = 7
N_TOP = 10
SCAN = np.geomspace(3.0, 9.0, 12)
FAILED = 10.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--experiment", type=Path, default=PROJECT_ROOT / "build" / "croma_waiting.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "build" / "croma_evt_fit")
    return parser.parse_args()


def decode(unit: np.ndarray) -> dict[str, float]:
    """Parameter values of a point in the unit cube."""
    values = {}
    for u, (name, (low, high)) in zip(unit, BOUNDS.items()):
        value = low + u * (high - low) if name == LINEAR else low * (high / low) ** u
        values[name] = round(float(value), 4)
    return values


def replica(job: tuple) -> dict:
    """One replica with parameter overrides; keep says whether the trajectory stays."""
    mode, run, seed, values, out_dir, keep = job
    name = "_".join(str(v) for v in values.values())
    extra = [text for key, value in values.items() for text in (f"--{key}", str(value))]
    row = fit.replica((mode, run, POINT, seed, out_dir / name), tuple(extra))
    if not keep:
        for path in (out_dir / name / mode).glob(f"{run}_*_s{seed}.sqlite*"):
            path.unlink()
    return {**row, **values, "condition": ablation.CONDITION[run]}


def scores(table: pd.DataFrame, exp: pd.DataFrame, keys: list[str]) -> pd.Series:
    """Mean score of every point over its runs and seeds."""
    joined = table.merge(exp, on="run", suffixes=("", "_exp"))
    joined["score"] = (np.abs(np.log(joined["depth_med"] / joined["depth_med_exp"]))
                       + np.abs(joined["frac_front3m"] - joined["frac_front3m_exp"])
                       + np.abs(np.log(joined["discharge_60s"].clip(lower=1) / joined["discharge_60s_exp"])))
    joined["score"] = joined["score"].fillna(FAILED)
    return joined.groupby(keys)["score"].mean().sort_values()


class Search:
    """Evaluates whole populations in parallel and keeps every replica."""

    def __init__(self, pool: ProcessPoolExecutor, exp: pd.DataFrame, output_dir: Path):
        self.pool = pool
        self.exp = exp
        self.output_dir = output_dir
        self.rows: list[dict] = []

    def run(self, mode: str, points: list[dict], runs, seeds, keep: bool = False) -> pd.DataFrame:
        jobs = [(mode, r, s, p, self.output_dir, keep) for p, r, s in itertools.product(points, runs, seeds)]
        return pd.DataFrame(list(self.pool.map(replica, jobs)))

    def population(self, units: np.ndarray) -> np.ndarray:
        points = [decode(u) for u in units.T]
        table = self.run("PVE", points, FIT_RUNS, [101])
        self.rows += table.to_dict("records")
        pd.DataFrame(self.rows).to_csv(self.output_dir / "search.csv", index=False)
        by_point = scores(table, self.exp, list(BOUNDS))
        values = np.array([by_point.loc[tuple(p.values())] for p in points])
        print(f"{len(self.rows) // len(FIT_RUNS)} points, best of this generation {values.min():.3f}", flush=True)
        return values


FIT_RUNS = [run for runs in fit.RUNS.values() for run in runs]


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    exp = pd.read_csv(args.experiment)[["run", *fit.MEASURES]]
    names = list(BOUNDS)
    with ProcessPoolExecutor(args.workers) as pool:
        search = Search(pool, exp, args.output_dir)
        differential_evolution(search.population, [(0.0, 1.0)] * len(BOUNDS), init="sobol",
                               popsize=POPULATION // len(BOUNDS), maxiter=GENERATIONS, tol=0, polish=False,
                               rng=1, vectorized=True, updating="deferred")
        ranked = scores(pd.DataFrame(search.rows), exp, names)
        top = [dict(zip(names, p)) for p in ranked.index[:N_TOP]]
        top_table = search.run("PVE", top, FIT_RUNS, fit.SEEDS)
        top_table.to_csv(args.output_dir / "top.csv", index=False)
        top_scores = scores(top_table, exp, names)
        best = dict(zip(names, top_scores.index[0]))
        print(top_scores.round(3).to_string(), flush=True)
        scan = search.run("V", [{"value-scale": round(float(a), 4)} for a in SCAN], FIT_RUNS, fit.SEEDS)
        scan.to_csv(args.output_dir / "value_scan.csv", index=False)
        scan_scores = scores(scan, exp, ["value-scale"])
        print(scan_scores.round(3).to_string(), flush=True)
        final = pd.concat([
            search.run("PVE", [best], ablation.CONDITION, ablation.SEEDS, keep=True),
            search.run("PVE_UNIFORM", [best], ablation.CONDITION, ablation.SEEDS, keep=True),
            search.run("V", [{"value-scale": scan_scores.index[0]}], ablation.CONDITION, ablation.SEEDS, keep=True),
        ])
    final.to_csv(args.output_dir / "final.csv", index=False)
    print(f"failed: {sum(int((t['status'] != 'ok').sum()) for t in (pd.DataFrame(search.rows), top_table, scan, final))}")
    means = ablation.summary(final)
    means.to_csv(args.output_dir / "means.csv")
    print(means.round(2).to_string())


if __name__ == "__main__":
    main()
