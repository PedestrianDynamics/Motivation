"""Value or payoff for hM? Fifth amendment of revision/croma_replica_plan.md.

PVE at the selected low-anchor point, hM runs, nM value range [1, 3],
payoff inflection q_0 varied (k_P = 14). Compared with the reported PVE
hM result (value [4, 7], q_0 = 0.4) from build/croma_anchor_fit.

  python scripts/croma_payoff_vs_value.py
"""

from __future__ import annotations

import argparse
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import croma_anchor_fit as fit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POINT = (1.3, 1.2, 0.1)
VALUE_RANGE = (1.0, 3.0)
Q0_LEVELS = [0.1, 0.2, 0.4, 0.6, 0.8]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--experiment", type=Path, default=PROJECT_ROOT / "build" / "croma_waiting.csv")
    parser.add_argument("--fit-dir", type=Path, default=PROJECT_ROOT / "build" / "croma_anchor_fit")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "build" / "croma_payoff_vs_value")
    return parser.parse_args()


def replica(job: tuple) -> dict:
    """Run fit.replica with the nM value range and one q_0 level."""
    run, seed, q0, out_dir = job
    sub = out_dir / f"q0_{q0}"
    sub.mkdir(parents=True, exist_ok=True)
    extra = ["--min-value", str(VALUE_RANGE[0]), "--max-value", str(VALUE_RANGE[1]), "--payoff-q0", str(q0)]
    original = fit.point_args
    fit.point_args = lambda *p: [*original(*p), *extra]
    try:
        row = fit.replica(("PVE", run, POINT, seed, sub))
    finally:
        fit.point_args = original
    return {**row, "q0": q0}


def run_score(table: pd.DataFrame, exp: pd.DataFrame) -> pd.Series:
    """Fit score per row, as in croma_anchor_fit.score."""
    m = table.merge(exp, on="run", suffixes=("", "_exp"))
    return (np.abs(np.log(m["depth_med"] / m["depth_med_exp"]))
            + np.abs(m["frac_front3m"] - m["frac_front3m_exp"])
            + np.abs(np.log(m["discharge_60s"].clip(lower=1) / m["discharge_60s_exp"])))


def main() -> None:
    args = parse_args()
    exp = pd.read_csv(args.experiment)
    jobs = [(run, seed, q0, args.output_dir)
            for q0, run, seed in itertools.product(Q0_LEVELS, fit.RUNS["hM"], fit.SEEDS)]
    with ProcessPoolExecutor(args.workers) as pool:
        table = pd.DataFrame(list(pool.map(replica, jobs)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "payoff_runs.csv", index=False)
    print(f"failed: {int((table['status'] != 'ok').sum())} of {len(table)}")

    payoff = table[table["status"] == "ok"].groupby(["q0", "run"])[fit.MEASURES].mean().reset_index()
    payoff["hypothesis"] = "payoff q0=" + payoff["q0"].astype(str)
    value = pd.read_csv(args.fit_dir / "selected_PVE.csv")
    value = value[value["run"].isin(fit.RUNS["hM"])][["run", *fit.MEASURES]].assign(hypothesis="value [4, 7]")
    both = pd.concat([value, payoff.drop(columns="q0")], ignore_index=True)
    both["score"] = run_score(both, exp).to_numpy()
    both.to_csv(args.output_dir / "comparison.csv", index=False)
    summary = both.groupby("hypothesis", sort=False)[[*fit.MEASURES, "score"]].agg(["min", "max"]).round(2)
    print(summary.to_string())
    print(exp[exp["run"].isin(fit.RUNS["hM"])][["run", *fit.MEASURES]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
