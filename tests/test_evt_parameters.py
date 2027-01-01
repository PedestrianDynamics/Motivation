"""Tests for the fitted expectancy and payoff parameters."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.motivation_model import EVPStrategy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import croma_evt_fit as evt


def strategy(**overrides) -> EVPStrategy:
    return EVPStrategy(motivation_door_center=(0.0, 0.0), agent_ids=[1], agent_positions=[(0.0, 1.0)], seed=101,
                       min_value=4, max_value=4, width=10.0, motivation_mode="PVE", **overrides)


def test_defaults_match_the_paper() -> None:
    motivation = strategy().motivation({"distance": 20.0, "agent_id": 1})
    assert motivation == pytest.approx(4 * 3 / 14 * (0.1 + 1.0))


def test_floor_and_scale_enter_the_motivation() -> None:
    motivation = strategy(value_scale=8.0, expectancy_floor=0.3).motivation({"distance": 20.0, "agent_id": 1})
    assert motivation == pytest.approx(4 / 8 * (0.3 + 1.0))


def test_unit_cube_spans_the_bounds() -> None:
    assert list(evt.decode(np.zeros(5)).values()) == pytest.approx([b[0] for b in evt.BOUNDS.values()])
    assert list(evt.decode(np.ones(5)).values()) == pytest.approx([b[1] for b in evt.BOUNDS.values()])


def test_failed_replica_costs_the_penalty() -> None:
    exp = pd.DataFrame([{"run": "a", "depth_med": 2.0, "frac_front3m": 0.5, "discharge_60s": 60}])
    table = pd.DataFrame([
        {"run": "a", "width": 1.0, "depth_med": 2.0, "frac_front3m": 0.6, "discharge_60s": 60},
        {"run": "a", "width": 2.0, "depth_med": np.nan, "frac_front3m": np.nan, "discharge_60s": np.nan},
    ])
    scores = evt.scores(table, exp, ["width"])
    assert scores.loc[1.0] == pytest.approx(0.1)
    assert scores.loc[2.0] == evt.FAILED
