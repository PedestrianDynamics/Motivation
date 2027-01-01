"""Pushing ratings against distance and rank in the corridor-width experiments.

Design fixed in revision/pushing_ratings_plan.md. Reads the annotated
trajectory files (*.txt) of doi:10.34735/ped.2022.4 and writes samples.csv
(one row per person and second), runs.csv (test values per run) and
profile.csv (share of pushing by rank group).

  python scripts/pushing_ratings.py --data-dir build/pushing_ratings
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FPS = 25
ENTRANCE = (0.0, -0.17)
NEIGHBOUR_RADIUS = 0.8
RANK_BINS = [0, 5, 10, 15, 25, 100]
ENTRY = re.compile(r"#\s*(\d*)\|Frame\s*(\d+):\s*(\w+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "build" / "pushing_ratings")
    return parser.parse_args()


def read_ratings(path: Path) -> pd.DataFrame:
    """(id, frame, state) of every annotated change; state 0 after the last one."""
    rows, person = [], None
    with path.open(errors="replace") as file:
        for line in file:
            if not line.startswith("#"):
                break
            match = ENTRY.match(line)
            if match is None:
                continue
            person = int(match[1]) if match[1] else person
            rows.append((person, int(match[2]), int(match[3]) if match[3].isdigit() else 0))
    return pd.DataFrame(rows, columns=["id", "frame", "state"])


def neighbours(group: pd.DataFrame) -> pd.Series:
    xy = group[["x", "y"]].to_numpy()
    counts = cKDTree(xy).query_ball_point(xy, NEIGHBOUR_RADIUS, return_length=True) - 1
    return pd.Series(counts, index=group.index)


def read_run(path: Path) -> pd.DataFrame:
    """One row per person and second in front of the entrance, with a rating."""
    traj = pd.read_csv(path, comment="#", sep=r"\s+", names=["id", "frame", "x", "y", "z"])
    passed = traj[traj["y"] <= ENTRANCE[1]].groupby("id")["frame"].min()
    limit = traj["id"].map(passed).fillna(np.inf)
    df = traj[(traj["frame"] < limit) & (traj["frame"] % FPS == 0)].sort_values("frame")
    ratings = read_ratings(path).sort_values("frame")
    df = pd.merge_asof(df, ratings, on="frame", by="id")
    df["distance"] = np.hypot(df["x"] - ENTRANCE[0], df["y"] - ENTRANCE[1])
    by_frame = df.groupby("frame")
    df["waiting"] = by_frame["id"].transform("size")
    df["rank"] = by_frame["distance"].rank(method="first")
    df["q"] = (df["rank"] - 1) / (df["waiting"].max() - 1)
    df["neighbours"] = pd.concat([neighbours(g) for _, g in by_frame])
    df["time"] = df["frame"] / FPS
    df = df[df["state"] > 0].copy()
    df["push"] = (df["state"] >= 3).astype(float)
    return df


def own_change(person: pd.DataFrame) -> float:
    """Share of pushing in the nearer minus the farther half of the distance range."""
    low, high = person["distance"].min(), person["distance"].max()
    if len(person) < 6 or high - low < 1.0:
        return float("nan")
    near = person["distance"] <= 0.5 * (low + high)
    return float(person.loc[near, "push"].mean() - person.loc[~near, "push"].mean())


def initial_correlation(df: pd.DataFrame) -> float:
    present = df[df["frame"] == 0].set_index("id")["distance"]
    start = df[(df["time"] < 3) & df["id"].isin(present.index)].groupby("id")["push"].mean()
    if start.nunique() < 2:
        return float("nan")
    return float(spearmanr(present.loc[start.index], start).statistic)


def behind_front(df: pd.DataFrame) -> float:
    full = df[df["waiting"] >= 15]
    return float(full.loc[full["rank"].between(6, 15), "push"].mean() - full.loc[full["rank"] <= 5, "push"].mean())


def person_regression(df: pd.DataFrame) -> dict[str, float]:
    """Coefficients of a linear model of pushing with one intercept per person."""
    columns = ["distance", "q", "time", "neighbours"]
    centred = df[[*columns, "push"]] - df.groupby("id")[[*columns, "push"]].transform("mean")
    coef, *_ = np.linalg.lstsq(centred[columns].to_numpy(), centred["push"].to_numpy(), rcond=None)
    return {f"b_{c}": float(b) for c, b in zip(columns, coef)}


def analyse(run: str, motivation: str, df: pd.DataFrame) -> dict:
    change = df.groupby("id")[["distance", "push"]].apply(own_change)
    return {"run": run, "motivation": motivation, "persons": df["id"].nunique(), "used": int(change.notna().sum()),
            "push_share": df["push"].mean(), "own_change": change.mean(),
            "initial_rho": initial_correlation(df), "behind_front": behind_front(df), **person_regression(df)}


def main() -> None:
    args = parse_args()
    samples, rows = [], []
    for path in sorted(args.data_dir.glob("*jointversion.txt")):
        name = re.search(r"PeTrack project: (\w+?_h[0-]).pet", path.read_text(errors="replace"))[1]
        motivation = "high" if name.endswith("h0") else "low"
        df = read_run(path).assign(run=name, motivation=motivation)
        samples.append(df)
        rows.append(analyse(name, motivation, df))
    runs, table = pd.DataFrame(rows), pd.concat(samples)
    table.to_csv(args.data_dir / "samples.csv", index=False)
    runs.to_csv(args.data_dir / "runs.csv", index=False)
    print(runs.round(2).to_string(index=False))
    for motivation, group in runs.groupby("motivation"):
        for column in runs.columns[5:]:
            values = group[column].dropna()
            p = wilcoxon(values, method="exact").pvalue
            print(f"{motivation:5s} {column:13s} mean {values.mean():+.3f}  positive {(values > 0).sum()}/{len(values)}  p = {p:.3f}")
    table["ranks"] = pd.cut(table["rank"], RANK_BINS)
    profile = table.groupby(["motivation", "run", "ranks"], observed=True)["push"].mean()
    profile = profile.groupby(["motivation", "ranks"], observed=True).mean().unstack()
    profile.to_csv(args.data_dir / "profile.csv")
    print(profile.round(2).to_string())


if __name__ == "__main__":
    main()
