"""Motivation-to-parameter mappings."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

MOTIVATION_LOW = 0.1
MOTIVATION_NORMAL = 1.0
MOTIVATION_HIGH = 3.0
DEFAULT_MOTIVATION_MIN = MOTIVATION_LOW

DEFAULT_MAPPING_BLOCK: dict[str, Any] = {
    "mapping_function": "logistic",
    "motivation_min": DEFAULT_MOTIVATION_MIN,
    "steepness": 2.0,
    "desired_speed_anchors": {"low": 0.5, "normal": 1.2, "high": 3.6},
    "time_gap_anchors": {"low": 2.0, "normal": 1.0, "high": 0.1},
    "buffer_anchors": {"low": 1.0, "normal": 0.1, "high": 0.0},
    "strength_neighbor_repulsion_anchors": {"low": 0.0, "normal": 0.1, "high": 0.9},
}


def clamp(value: float, min_value: float, max_value: float) -> float:
    """Clamp value into [min_value, max_value]."""
    return max(min_value, min(value, max_value))


def clamp_motivation(
    motivation: float,
    normal_v_0: float,
    motivation_min: float = DEFAULT_MOTIVATION_MIN,
) -> float:
    """Clamp motivation to the supported mapping domain."""
    _ = normal_v_0
    return clamp(motivation, motivation_min, MOTIVATION_HIGH)


@dataclass(frozen=True)
class AnchorValues:
    """Low/normal/high values."""

    low: float
    normal: float
    high: float

    @classmethod
    def from_dict(
        cls, values: dict[str, Any], defaults: dict[str, float]
    ) -> AnchorValues:
        """Create anchor values from a dict and defaults."""
        return cls(
            low=float(values.get("low", defaults["low"])),
            normal=float(values.get("normal", defaults["normal"])),
            high=float(values.get("high", defaults["high"])),
        )

    def as_dict(self) -> dict[str, float]:
        """Serialize to plain dictionary."""
        return {"low": self.low, "normal": self.normal, "high": self.high}

    def is_monotonic(self) -> bool:
        """Check if low->normal->high is monotonic."""
        return (self.low <= self.normal <= self.high) or (
            self.low >= self.normal >= self.high
        )


@dataclass(frozen=True)
class LogisticCurve:
    """Two logistic halves with one steepness, joined at the normal anchor.

    Each half runs from the normal anchor to the low or high anchor, so the
    low anchor has no effect above normal motivation, nor the high one below.
    """

    anchors: AnchorValues
    steepness: float

    def __post_init__(self) -> None:
        if not self.anchors.is_monotonic():
            raise ValueError(
                "Anchor values must be monotonic for logistic mapping. "
                f"Got low={self.anchors.low}, normal={self.anchors.normal}, "
                f"high={self.anchors.high}."
            )
        if self.steepness <= 0:
            raise ValueError(f"steepness must be positive. Got {self.steepness}.")

    def evaluate(self, x: float) -> float:
        """Evaluate with hard endpoint clamping."""
        if x <= MOTIVATION_LOW:
            return self.anchors.low
        if x >= MOTIVATION_HIGH:
            return self.anchors.high

        x_end, y_end = MOTIVATION_HIGH, self.anchors.high
        if x < MOTIVATION_NORMAL:
            x_end, y_end = MOTIVATION_LOW, self.anchors.low
        fraction = math.tanh(self.steepness * (x - MOTIVATION_NORMAL) / 2) / math.tanh(
            self.steepness * (x_end - MOTIVATION_NORMAL) / 2
        )
        return self.anchors.normal + (y_end - self.anchors.normal) * fraction


def merge_mapping_block(motivation_parameters: dict[str, Any]) -> dict[str, Any]:
    """Merge mapping settings with defaults."""
    merged = copy.deepcopy(DEFAULT_MAPPING_BLOCK)
    for key in (
        "mapping_function",
        "motivation_min",
        "steepness",
    ):
        if key in motivation_parameters:
            merged[key] = motivation_parameters[key]

    for key in (
        "desired_speed_anchors",
        "time_gap_anchors",
        "buffer_anchors",
        "strength_neighbor_repulsion_anchors",
    ):
        if isinstance(motivation_parameters.get(key), dict):
            merged[key].update(motivation_parameters[key])

    return merged


def ensure_mapping_block(motivation_parameters: dict[str, Any]) -> dict[str, Any]:
    """Ensure mapping defaults exist in config and return merged block."""
    merged = merge_mapping_block(motivation_parameters)
    motivation_parameters.update(merged)
    return merged


@dataclass
class MotivationParameterMapper:
    """Map motivation to CFSM parameters."""

    mapping_block: dict[str, Any]
    normal_v_0: float
    range_default: float

    def __post_init__(self) -> None:
        block = merge_mapping_block(self.mapping_block)
        self.mapping_function = str(block["mapping_function"])
        if self.mapping_function != "logistic":
            raise ValueError(
                f"Unsupported mapping_function '{self.mapping_function}'. Use 'logistic'."
            )
        self.motivation_min = float(block["motivation_min"])
        self.steepness = float(block["steepness"])

        self.desired_speed_anchors = AnchorValues.from_dict(
            block["desired_speed_anchors"], DEFAULT_MAPPING_BLOCK["desired_speed_anchors"]
        )
        self.time_gap_anchors = AnchorValues.from_dict(
            block["time_gap_anchors"], DEFAULT_MAPPING_BLOCK["time_gap_anchors"]
        )
        self.buffer_anchors = AnchorValues.from_dict(
            block["buffer_anchors"], DEFAULT_MAPPING_BLOCK["buffer_anchors"]
        )
        self.strength_anchors = AnchorValues.from_dict(
            block["strength_neighbor_repulsion_anchors"],
            DEFAULT_MAPPING_BLOCK["strength_neighbor_repulsion_anchors"],
        )

        self.mapping_block["steepness"] = self.steepness

        self.speed_curve = LogisticCurve(self.desired_speed_anchors, self.steepness)
        self.time_gap_curve = LogisticCurve(self.time_gap_anchors, self.steepness)
        self.buffer_curve = LogisticCurve(self.buffer_anchors, self.steepness)
        self.strength_curve = LogisticCurve(self.strength_anchors, self.steepness)

    def clamp_motivation(self, motivation: float) -> float:
        """Clamp motivation according to configured lower bound and physical upper bound."""
        return clamp_motivation(
            motivation,
            normal_v_0=self.normal_v_0,
            motivation_min=self.motivation_min,
        )

    def max_motivation(self) -> float:
        """Return normalized maximum motivation."""
        return MOTIVATION_HIGH

    def desired_speed(self, motivation: float) -> float:
        """Desired speed mapping."""
        m = self.clamp_motivation(motivation)
        return self.speed_curve.evaluate(m)

    def time_gap(self, motivation: float, normal_time_gap: float) -> float:
        """Time gap mapping."""
        m = self.clamp_motivation(motivation)
        return self.time_gap_curve.evaluate(m)

    def buffer(self, motivation: float) -> float:
        """Buffer mapping."""
        m = self.clamp_motivation(motivation)
        return self.buffer_curve.evaluate(m)

    def strength_neighbor_repulsion(self, motivation: float) -> float:
        """Neighbor repulsion strength mapping."""
        m = self.clamp_motivation(motivation)
        return self.strength_curve.evaluate(m)

    def range_neighbor_repulsion(self, motivation: float) -> float:
        """Neighbor repulsion range mapping."""
        _ = motivation
        return self.range_default

    def sample_curve_data(
        self, normal_time_gap: float, num_points: int = 200
    ) -> dict[str, list[float]]:
        """Sample mapping curves for plotting."""
        lower = self.motivation_min
        upper = max(MOTIVATION_HIGH, self.max_motivation())
        step = (upper - lower) / (num_points - 1)
        motivation_values = [lower + step * i for i in range(num_points)]
        return {
            "motivation": motivation_values,
            "desired_speed": [self.desired_speed(float(m)) for m in motivation_values],
            "time_gap": [
                self.time_gap(float(m), normal_time_gap) for m in motivation_values
            ],
            "buffer": [self.buffer(float(m)) for m in motivation_values],
            "strength_neighbor_repulsion": [
                self.strength_neighbor_repulsion(float(m)) for m in motivation_values
            ],
            "range_neighbor_repulsion": [
                self.range_neighbor_repulsion(float(m)) for m in motivation_values
            ],
        }


def plot_parameter_mappings(
    mapper: MotivationParameterMapper, normal_time_gap: float
) -> Any:
    """Plot active motivation-to-parameter mappings."""
    import matplotlib.pyplot as plt

    data = mapper.sample_curve_data(normal_time_gap=normal_time_gap, num_points=300)
    fig, axes = plt.subplots(3, 2, figsize=(10, 10))

    plots = [
        ("desired_speed", "Desired speed", "m/s"),
        ("time_gap", "Time gap", "s"),
        ("buffer", "Buffer", "m"),
        ("strength_neighbor_repulsion", "Strength neighbor repulsion", "-"),
        ("range_neighbor_repulsion", "Range neighbor repulsion", "m"),
    ]
    anchors_by_key = {
        "desired_speed": mapper.desired_speed_anchors,
        "time_gap": mapper.time_gap_anchors,
        "buffer": mapper.buffer_anchors,
        "strength_neighbor_repulsion": mapper.strength_anchors,
        "range_neighbor_repulsion": AnchorValues(
            low=mapper.range_default,
            normal=mapper.range_default,
            high=mapper.range_default,
        ),
    }

    axes_flat = axes.flatten()
    for idx, (key, title, unit) in enumerate(plots):
        ax = axes_flat[idx]
        ax.plot(data["motivation"], data[key], lw=2)
        ax.set_title(title)
        ax.set_xlabel("Motivation")
        ax.set_ylabel(unit)
        ax.axvline(MOTIVATION_LOW, color="gray", ls="--", lw=0.8)
        ax.axvline(MOTIVATION_NORMAL, color="gray", ls="--", lw=0.8)
        ax.axvline(MOTIVATION_HIGH, color="gray", ls="--", lw=0.8)
        anchors = anchors_by_key[key]
        for y in (anchors.low, anchors.normal, anchors.high):
            ax.axhline(y, color="gray", ls=":", lw=0.8, alpha=0.8)
        if key != "range_neighbor_repulsion":
            y_norm = anchors.normal
            ax.scatter([MOTIVATION_NORMAL], [y_norm], color="tab:green", s=28, zorder=5)
            ax.text(
                MOTIVATION_NORMAL,
                y_norm,
                "  normal anchor",
                fontsize=8,
                va="bottom",
                color="tab:green",
            )

    axes_flat[-1].axis("off")
    fig.suptitle("Active Motivation Parameter Mapping")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    return fig
