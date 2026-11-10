"""Number of rewarded places. Seventh amendment of revision/croma_replica_plan.md.

PVE at the selected low-anchor point, the three hM entry sequences with
the hM value range, payoff inflection q_0 varied as the share of
rewarded places (k_P = 14). A prediction; no experiment is compared.
Control: model V at the lowest and highest q_0 must give the same
trajectory, because it does not contain the payoff.

  python scripts/croma_reward_places.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pedpy
import shapely
from pedpy import Cutoff, compute_individual_voronoi_polygons

sys.path.insert(0, str(Path(__file__).resolve().parent))
import croma_anchor_fit as fit
from experimental_rank_area import load_walkable_area

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POINT = (1.0, 1.2, 0.1)
RUNS = ["2C070", "2C120", "2C080"]
Q0_LEVELS = [0.1, 0.2, 0.4, 0.6, 0.8]
CORE_AREA = 0.25
MIN_RISE = 0.10
CONTROL = ("2C070", 101)
MEASURES = ["core_frac", *fit.MEASURES]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "build" / "croma_reward_places")
    return parser.parse_args()


def trajectory_path(row: dict, sub: Path) -> Path:
    name = f"{row['run']}_b{row['buffer']}_v{row['speed']}_a{row['strength']}_s{row['seed']}.sqlite"
    return sub / row["mode"] / name


def load_trajectory(path: Path) -> tuple[pd.DataFrame, float, int]:
    """Trajectory, frame rate and the frame at which the door opens."""
    record = json.loads(path.with_suffix(".json").read_text())
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as con:
        df = pd.read_sql("SELECT frame, id, pos_x AS x, pos_y AS y FROM trajectory_data", con)
        fps = float(dict(con.execute("SELECT key, value FROM metadata").fetchall())["fps"])
    return df, fps, round(record["door_open_s"] * fps)


def core_fraction(path: Path) -> float:
    """Share of people at door opening with a Voronoi area below CORE_AREA."""
    df, fps, open_frame = load_trajectory(path)
    walkable = load_walkable_area(None)
    at_open = df[df["frame"] == open_frame]
    at_open = at_open[shapely.contains_xy(walkable.polygon, at_open["x"].to_numpy(), at_open["y"].to_numpy())]
    cells = compute_individual_voronoi_polygons(
        traj_data=pedpy.TrajectoryData(at_open.copy(), frame_rate=fps),
        walkable_area=walkable, cut_off=Cutoff(radius=1.0, quad_segments=3),
    )
    return float((cells["polygon"].apply(lambda p: p.area) < CORE_AREA).mean())


def replica(job: tuple) -> dict:
    """Run fit.replica with one q_0 level and add the core fraction."""
    mode, run, seed, q0, out_dir = job
    sub = out_dir / f"q0_{q0}"
    sub.mkdir(parents=True, exist_ok=True)
    original = fit.point_args
    fit.point_args = lambda *p: [*original(*p), "--payoff-q0", str(q0)]
    try:
        row = fit.replica((mode, run, POINT, seed, sub))
    finally:
        fit.point_args = original
    if row["status"] == "ok":
        row["core_frac"] = core_fraction(trajectory_path(row, sub))
    return {**row, "q0": q0}


def control_identical(table: pd.DataFrame, out_dir: Path) -> bool:
    """Model V must give the same trajectory at the lowest and highest q_0."""
    rows = table[table["mode"] == "V"].sort_values("q0").to_dict("records")
    frames = [load_trajectory(trajectory_path(r, out_dir / f"q0_{r['q0']}"))[0] for r in rows]
    return len(frames) == 2 and frames[0].equals(frames[1])


def rule(means: pd.DataFrame) -> pd.DataFrame:
    """Per run: core fraction never decreases with q_0 and rises by MIN_RISE."""
    core = means.pivot(index="run", columns="q0", values="core_frac")[Q0_LEVELS]
    monotone = (core.diff(axis=1).iloc[:, 1:] >= 0).all(axis=1)
    rise = core[Q0_LEVELS[-1]] - core[Q0_LEVELS[0]]
    return pd.DataFrame({"monotone": monotone, "rise": rise.round(3), "holds": monotone & (rise >= MIN_RISE)})


def main() -> None:
    args = parse_args()
    jobs = [("PVE", run, seed, q0, args.output_dir)
            for q0, run, seed in itertools.product(Q0_LEVELS, RUNS, fit.SEEDS)]
    jobs += [("V", *CONTROL, q0, args.output_dir) for q0 in (Q0_LEVELS[0], Q0_LEVELS[-1])]
    with ProcessPoolExecutor(args.workers) as pool:
        table = pd.DataFrame(list(pool.map(replica, jobs)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "runs.csv", index=False)
    print(f"failed: {int((table['status'] != 'ok').sum())} of {len(table)}")

    ok = table[(table["status"] == "ok") & (table["mode"] == "PVE")]
    means = ok.groupby(["run", "q0"])[MEASURES].mean().reset_index()
    means.to_csv(args.output_dir / "means.csv", index=False)
    print(means.round(2).to_string(index=False))
    verdict = rule(means)
    verdict.to_csv(args.output_dir / "rule.csv")
    print(verdict.to_string())
    print(f"control V identical at q0 {Q0_LEVELS[0]} and {Q0_LEVELS[-1]}: {control_identical(table, args.output_dir)}")


if __name__ == "__main__":
    main()
