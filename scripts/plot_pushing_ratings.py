"""Share of pushing by rank, and its change within persons, in the corridor-width experiments.

Reads samples.csv and runs.csv written by pushing_ratings.py.

  python scripts/plot_pushing_ratings.py --input-dir build/pushing_ratings
writes pushing_by_rank.pdf/.png to the paper's figures/ directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RANK_BINS = [0, 5, 10, 15, 25, 100]
RANK_LABELS = ["1–5", "6–10", "11–15", "16–25", ">25"]
STYLES = {
    "high": {"label": "High motivation", "color": "#bd0c0c", "ls": "-", "marker": "o"},
    "low": {"label": "Low motivation", "color": "#446485", "ls": "--", "marker": "s"},
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "build" / "pushing_ratings")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT.parent / "motivation-for-springer" / "figures")
    return parser.parse_args()


def plot_profile(ax, samples):
    """Share of pushing by rank group: one thin line per run, bold mean over runs."""
    samples = samples.assign(group=pd.cut(samples["rank"], RANK_BINS, labels=False))
    share = samples.groupby(["motivation", "run", "group"])["push"].mean().unstack()
    for motivation, st in STYLES.items():
        for _, row in share.loc[motivation].iterrows():
            ax.plot(row.index, row, color=st["color"], ls=st["ls"], lw=0.6, alpha=0.35)
        ax.plot(share.columns, share.loc[motivation].mean(), color=st["color"], ls=st["ls"], lw=1.8,
                marker=st["marker"], ms=4, label=st["label"])
    ax.set_xticks(range(len(RANK_LABELS)), RANK_LABELS)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Rank to the entrance", color="dimgrey")
    ax.set_ylabel("Share of time pushing", color="dimgrey")
    ax.legend(fontsize=7, loc="upper right", frameon=True, facecolor="white", framealpha=0.8, edgecolor="lightgrey")


def plot_own_change(ax, runs):
    """Change of pushing within persons: one marker per run, bar for the mean."""
    for x, (motivation, st) in enumerate(STYLES.items()):
        values = np.sort(runs.loc[runs["motivation"] == motivation, "own_change"])
        ax.plot(x + np.linspace(-0.15, 0.15, len(values)), values, ls="", marker=st["marker"], ms=4,
                color=st["color"], alpha=0.7)
        ax.hlines(values.mean(), x - 0.25, x + 0.25, color=st["color"], lw=1.8)
        ax.text(x + 0.29, values.mean(), f"{values.mean():+.2f}", va="center", fontsize=8, color="dimgrey")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks([0, 1], ["High", "Low"])
    ax.set_xlim(-0.5, 1.65)
    ax.set_ylabel("Nearer minus farther half", color="dimgrey")
    ax.set_xlabel("Motivation", color="dimgrey")


def main():
    """Save pushing_by_rank.pdf and .png in the output directory."""
    args = parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.5), dpi=150, width_ratios=[1.5, 1], layout="constrained")
    plot_profile(axes[0], pd.read_csv(args.input_dir / "samples.csv"))
    plot_own_change(axes[1], pd.read_csv(args.input_dir / "runs.csv"))
    for ax, letter in zip(axes, "ab"):
        ax.grid(axis="y", color="lightgrey", lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelcolor="dimgrey")
        ax.set_title(f"({letter})", loc="left", fontsize=9, fontweight="bold")
    for suffix in ("pdf", "png"):
        fig.savefig(args.output_dir / f"pushing_by_rank.{suffix}", dpi=150)


if __name__ == "__main__":
    main()
