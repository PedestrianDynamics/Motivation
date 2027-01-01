"""Replay the four CroMa runs not used in the fit. Sixth amendment of
revision/croma_replica_plan.md.

All three arms at their selected points, value range by the run's label,
nothing fitted. Writes the replica outputs and selected_<mode>.csv files
in the layout of build/croma_anchor_fit, so that

  python scripts/croma_timeseries.py --replica-dir build/croma_other_runs ...

adds the stand-then-advance share.

  python scripts/croma_other_runs.py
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
RUNS = {"1C070": "nM", "2C080": "hM", "2C130": "nM", "2C150": "nM"}
POINTS = {
    ("BASE_MODEL", "nM"): (1.0, 1.2, 0.1),
    ("BASE_MODEL", "hM"): (0.1, 1.2, 0.5),
    ("V", "nM"): (1.3, 1.2, 0.1),
    ("V", "hM"): (1.3, 1.2, 0.1),
    ("PVE", "nM"): (1.3, 1.2, 0.1),
    ("PVE", "hM"): (1.3, 1.2, 0.1),
}
MODES = ["BASE_MODEL", "V", "PVE"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--experiment", type=Path, default=PROJECT_ROOT / "build" / "croma_waiting.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "build" / "croma_other_runs")
    return parser.parse_args()


def replica(job: tuple) -> dict:
    mode, run, seed, out_dir = job
    condition = RUNS[run]
    return {**fit.replica((mode, run, POINTS[mode, condition], seed, out_dir)), "condition": condition}


def main() -> None:
    args = parse_args()
    jobs = [(mode, run, seed, args.output_dir)
            for mode, run, seed in itertools.product(MODES, RUNS, fit.SEEDS)]
    with ProcessPoolExecutor(args.workers) as pool:
        table = pd.DataFrame(list(pool.map(replica, jobs)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "runs.csv", index=False)
    print(f"failed: {int((table['status'] != 'ok').sum())} of {len(table)}")
    for mode in MODES:
        pd.DataFrame([{"mode": mode, "condition": c, "buffer": POINTS[mode, c][0],
                       "speed": POINTS[mode, c][1], "strength": POINTS[mode, c][2], "run": r}
                      for r, c in RUNS.items()]).to_csv(args.output_dir / f"selected_{mode}.csv", index=False)
    means = table[table["status"] == "ok"].groupby(["run", "mode"], sort=False)[fit.MEASURES].mean()
    exp = pd.read_csv(args.experiment).set_index("run").loc[list(RUNS), fit.MEASURES]
    exp.index = pd.MultiIndex.from_product([exp.index, ["experiment"]])
    print(pd.concat([means, exp]).sort_index(level=0, sort_remaining=False).round(2).to_string())


if __name__ == "__main__":
    main()
