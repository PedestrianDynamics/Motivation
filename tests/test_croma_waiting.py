"""Tests for the waiting-phase measures at door opening."""

import sys
from pathlib import Path

import pandas as pd
import pedpy
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from croma_waiting import waiting_measures


def test_person_past_the_door_is_not_part_of_the_waiting_crowd() -> None:
    y_at_open = {1: 20.1, 2: 19.0, 3: 18.0, 4: 17.0, 5: 15.0, 6: 14.0}
    rows = [{"id": i, "frame": f, "x": 0.3 * (i % 2), "y": y - 0.2 * (1 - f)}
            for i, y in y_at_open.items() for f in (0, 1)]
    walkable = pedpy.WalkableArea([(-5, 0), (5, 0), (5, 25), (-5, 25)])

    measures = waiting_measures(pd.DataFrame(rows), 1.0, 1, walkable)

    assert measures["n_at_open"] == 5
    assert measures["depth_med"] == pytest.approx(2.0)
    assert measures["frac_front3m"] == pytest.approx(3 / 5)
