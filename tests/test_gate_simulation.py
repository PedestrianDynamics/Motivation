"""Tests for the gate simulation on JuPedSim 2.0."""

from __future__ import annotations

from pathlib import Path

import pedpy
import pytest
from shapely import box, union_all

from src.gate_simulation import (
    STATE_FIELDS,
    AgentParameters,
    GateSimulation,
    read_sqlite_file,
)

ROOM = box(-2, 0, 2, 5)
CLOSED = union_all([ROOM, box(-0.5, 5, 0.5, 5.5)])
OPEN = union_all([ROOM, box(-0.5, 5, 0.5, 7)])
STARTS = [(-1.0, 1.0), (0.0, 1.0), (1.0, 1.0), (0.0, 2.0)]


def make(path: Path, geometry=CLOSED) -> GateSimulation:
    simulation = GateSimulation(geometry, 0.01, path, 5, gate=(0.0, 5.49))
    exit_id = simulation.add_exit_stage(box(-0.4, 6.4, 0.4, 6.9))
    for start in STARTS:
        parameters = AgentParameters(exit_id, {"radius": 0.15}, start)
        simulation.add_agent(parameters)
    return simulation


def advance(simulation: GateSimulation, steps: int) -> None:
    for _ in range(steps):
        simulation.iterate()


def test_switch_keeps_ids_positions_and_state(tmp_path: Path) -> None:
    simulation = make(tmp_path / "a.sqlite")
    advance(simulation, 200)
    simulation.agents()[0].model.time_gap = 0.5

    def snapshot() -> dict:
        return {
            a.id: (a.position, [getattr(a.model, f) for f in STATE_FIELDS])
            for a in simulation.agents()
        }

    before = snapshot()
    simulation.switch_geometry(OPEN)
    assert snapshot() == before
    assert sorted(before) == [1, 2, 3, 4]
    assert simulation.iteration_count() == 200


def test_switch_accepts_overlapping_agents(tmp_path: Path) -> None:
    simulation = make(tmp_path / "a.sqlite")
    for agent in simulation.agents():
        agent.model.radius = 0.9
    simulation.switch_geometry(OPEN)
    assert [a.model.radius for a in simulation.agents()] == [0.9] * 4


def test_gate_holds_agents_until_it_opens(tmp_path: Path) -> None:
    simulation = make(tmp_path / "a.sqlite")
    advance(simulation, 1500)
    assert simulation.agent_count() == 4
    assert max(a.position[1] for a in simulation.agents()) < 5.5
    simulation.switch_geometry(OPEN)
    advance(simulation, 1500)
    assert simulation.agent_count() == 0


def test_time_gap_below_model_range_is_rejected(tmp_path: Path) -> None:
    simulation = make(tmp_path / "a.sqlite")
    with pytest.raises(ValueError):
        simulation.agents()[0].model.time_gap = 0.01


def test_output_is_readable_by_pedpy(tmp_path: Path) -> None:
    path = tmp_path / "a.sqlite"
    simulation = make(path)
    advance(simulation, 100)
    simulation.switch_geometry(OPEN)
    advance(simulation, 100)
    simulation.close()
    loaded = pedpy.load_trajectory_from_jupedsim_sqlite(path)
    assert loaded.frame_rate == pytest.approx(20)
    assert sorted(loaded.data["frame"].unique()) == list(range(41))
    trajectory, area = read_sqlite_file(path)
    assert len(trajectory.data) == len(loaded.data) == 41 * 4
    assert area.polygon.equals(CLOSED)
