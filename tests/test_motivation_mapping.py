"""Tests for motivation mapping utilities."""

from __future__ import annotations

import math

import pytest

from src.motivation_mapping import (
    MOTIVATION_HIGH,
    MOTIVATION_LOW,
    MOTIVATION_NORMAL,
    AnchorValues,
    LogisticCurve,
    MotivationParameterMapper,
    clamp_motivation,
)


@pytest.mark.parametrize("steepness", [1.0, 2.0, 4.0])
@pytest.mark.parametrize("low", [0.6, 0.8, 1.0, 1.2])
def test_curve_passes_through_all_anchors(low: float, steepness: float) -> None:
    curve = LogisticCurve(AnchorValues(low=low, normal=1.2, high=3.6), steepness)
    assert math.isclose(curve.evaluate(MOTIVATION_LOW), low)
    assert math.isclose(curve.evaluate(MOTIVATION_LOW + 1e-9), low, abs_tol=1e-6)
    assert math.isclose(curve.evaluate(MOTIVATION_NORMAL), 1.2)
    assert math.isclose(curve.evaluate(MOTIVATION_HIGH - 1e-9), 3.6, abs_tol=1e-6)
    assert math.isclose(curve.evaluate(MOTIVATION_HIGH), 3.6)


def test_low_anchor_has_no_effect_above_normal_motivation() -> None:
    slow = LogisticCurve(AnchorValues(low=0.6, normal=1.2, high=3.6), 2.0)
    flat = LogisticCurve(AnchorValues(low=1.2, normal=1.2, high=3.6), 2.0)
    assert slow.evaluate(0.5) < flat.evaluate(0.5) == 1.2
    for m in (1.0, 1.1, 1.5, 2.0, 2.9):
        assert slow.evaluate(m) == flat.evaluate(m)
    assert math.isclose(flat.evaluate(1.5), 2.3504, abs_tol=1e-4)


def test_clamp_motivation_normalized_bounds() -> None:
    assert math.isclose(clamp_motivation(10.0, normal_v_0=1.2), 3.0)
    assert math.isclose(clamp_motivation(-1.0, normal_v_0=0.9), 0.1)
    assert math.isclose(clamp_motivation(0.2, normal_v_0=1.2), 0.2)


def test_mapper_anchor_hits_and_constant_range() -> None:
    mapper = MotivationParameterMapper(
        mapping_block={
            "mapping_function": "logistic",
            "motivation_min": 0.1,
            "desired_speed_anchors": {"low": 0.5, "normal": 1.2, "high": 3.6},
            "time_gap_anchors": {"low": 2.0, "normal": 1.0, "high": 0.1},
            "buffer_anchors": {"low": 1.0, "normal": 0.1, "high": 0.0},
            "strength_neighbor_repulsion_anchors": {
                "low": 0.1,
                "normal": 0.6,
                "high": 0.9,
            },
        },
        normal_v_0=1.2,
        range_default=0.4,
    )

    assert math.isclose(mapper.max_motivation(), 3.0, rel_tol=0.0, abs_tol=1e-12)

    assert math.isclose(mapper.desired_speed(MOTIVATION_LOW), 0.5, abs_tol=1e-6)
    assert math.isclose(mapper.desired_speed(MOTIVATION_NORMAL), 1.2, abs_tol=0.3)
    assert math.isclose(mapper.desired_speed(MOTIVATION_HIGH), 3.6, abs_tol=1e-6)

    assert math.isclose(mapper.time_gap(MOTIVATION_LOW, 1.0), 2.0, abs_tol=1e-6)
    assert math.isclose(mapper.time_gap(MOTIVATION_NORMAL, 1.0), 1.0, abs_tol=0.01)
    assert math.isclose(mapper.time_gap(MOTIVATION_HIGH, 1.0), 0.1, abs_tol=1e-6)

    assert math.isclose(mapper.buffer(MOTIVATION_LOW), 1.0, abs_tol=1e-6)
    assert math.isclose(mapper.buffer(MOTIVATION_NORMAL), 0.1, abs_tol=1e-4)
    assert math.isclose(mapper.buffer(MOTIVATION_HIGH), 0.0, abs_tol=1e-9)

    assert math.isclose(
        mapper.strength_neighbor_repulsion(MOTIVATION_LOW), 0.1, abs_tol=1e-6
    )
    assert math.isclose(
        mapper.strength_neighbor_repulsion(MOTIVATION_NORMAL), 0.6, abs_tol=1e-4
    )
    assert math.isclose(
        mapper.strength_neighbor_repulsion(MOTIVATION_HIGH), 0.9, abs_tol=1e-6
    )

    for motivation in [0.1, 0.5, 1.0, 2.0, 3.0]:
        assert math.isclose(
            mapper.range_neighbor_repulsion(motivation), 0.4, abs_tol=1e-12
        )


def test_mapper_monotonicity_for_default_anchors() -> None:
    mapper = MotivationParameterMapper(
        mapping_block={
            "mapping_function": "logistic",
            "motivation_min": 0.1,
            "desired_speed_anchors": {"low": 0.5, "normal": 1.2, "high": 3.6},
            "time_gap_anchors": {"low": 2.0, "normal": 1.0, "high": 0.1},
            "buffer_anchors": {"low": 1.0, "normal": 0.1, "high": 0.0},
            "strength_neighbor_repulsion_anchors": {
                "low": 0.1,
                "normal": 0.6,
                "high": 0.9,
            },
        },
        normal_v_0=1.2,
        range_default=0.4,
    )

    motivations = [0.1, 0.5, 1.0, 2.0, 3.0]
    speeds = [mapper.desired_speed(m) for m in motivations]
    time_gaps = [mapper.time_gap(m, 1.0) for m in motivations]
    buffers = [mapper.buffer(m) for m in motivations]
    strengths = [mapper.strength_neighbor_repulsion(m) for m in motivations]

    assert speeds == sorted(speeds)
    assert strengths == sorted(strengths)
    assert time_gaps == sorted(time_gaps, reverse=True)
    assert buffers == sorted(buffers, reverse=True)


def test_non_monotonic_strength_anchors_raise_explicit_error() -> None:
    with pytest.raises(ValueError, match="must be monotonic"):
        MotivationParameterMapper(
            mapping_block={
                "mapping_function": "logistic",
                "motivation_min": 0.1,
                "desired_speed_anchors": {"low": 0.5, "normal": 1.2, "high": 3.6},
                "time_gap_anchors": {"low": 2.0, "normal": 1.0, "high": 0.1},
                "buffer_anchors": {"low": 1.0, "normal": 0.1, "high": 0.0},
                "strength_neighbor_repulsion_anchors": {
                    "low": 0.9,
                    "normal": 0.6,
                    "high": 0.9,
                },
            },
            normal_v_0=1.2,
            range_default=0.4,
        )


def test_logistic_mapping_keeps_monotonicity() -> None:
    mapper = MotivationParameterMapper(
        mapping_block={
            "mapping_function": "logistic",
            "motivation_min": 0.1,
            "desired_speed_anchors": {"low": 0.5, "normal": 1.2, "high": 3.6},
            "time_gap_anchors": {"low": 2.0, "normal": 1.0, "high": 0.1},
            "buffer_anchors": {"low": 1.0, "normal": 0.1, "high": 0.0},
            "strength_neighbor_repulsion_anchors": {
                "low": 0.1,
                "normal": 0.6,
                "high": 0.9,
            },
        },
        normal_v_0=1.2,
        range_default=0.4,
    )
    values = [mapper.desired_speed(m) for m in [0.1, 1.0, 2.0, 3.0]]
    assert values == sorted(values)


def test_steepness_is_shared_by_all_curves() -> None:
    mapper = MotivationParameterMapper(
        mapping_block={"steepness": 4.0}, normal_v_0=1.2, range_default=0.4
    )
    curves = (mapper.speed_curve, mapper.time_gap_curve, mapper.buffer_curve, mapper.strength_curve)
    assert {curve.steepness for curve in curves} == {4.0}


def test_steepness_must_be_positive() -> None:
    with pytest.raises(ValueError, match="steepness must be positive"):
        LogisticCurve(AnchorValues(low=0.5, normal=1.2, high=3.6), 0.0)
