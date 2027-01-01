"""Tests for the uniform-value arm of the CROMA replica."""

from scripts.croma_anchor_fit import mode_args
from scripts.croma_replica import set_uniform_value
from src.motivation_model import EVPStrategy


def test_all_agents_share_the_middle_of_the_range() -> None:
    parameters = {"min_value": 4, "max_value": 7}
    set_uniform_value(parameters)
    strategy = EVPStrategy(
        motivation_door_center=(0.0, 0.0),
        agent_ids=[1, 2, 3],
        agent_positions=[(0.0, 1.0), (0.0, 2.0), (0.0, 3.0)],
        seed=101,
        **parameters,
    )
    assert set(strategy.pedestrian_value.values()) == {5.5}


def test_only_the_uniform_arm_gets_the_flag() -> None:
    assert mode_args("PVE_UNIFORM") == ["--mode", "PVE", "--uniform-value"]
    assert mode_args("PVE") == ["--mode", "PVE"]
