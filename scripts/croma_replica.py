"""Replay a CROMA entrance run in the EVP simulation.

Design fixed in revision/croma_replica_plan.md. Every participant enters
at the position and time of their first observation in the experiment;
the door stays closed until the measured opening time (first person at
y >= 20 m), then opens. The run ends when everyone has passed the door
or after --after-open seconds.

The simulation itself is simulation.py's: the same geometry (closed and
open), MotivationCollisionFreeSpeedModel, agent parameters, motivation model and
per-agent parameter update. Only the population (entries replayed
instead of placed at t = 0) and the door timing differ.

  --mode BASE_MODEL  static: every agent keeps normal_v_0 / normal_time_gap
  --mode V           static individual values from [min_value, max_value]
  --mode PVE         full EVP
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import simulation as sim_mod

CROMA_FPS = 50.0
DOOR_Y = 20.0
FREE_SPACING = 0.02  # extra clearance when placing an entrant [m]
GIVE_UP_S = 10.0  # drop an entrant that finds no free spot for this long
# entrants are placed only here, inside the corridor walls of simulation.py
CORRIDOR = shapely.box(-3.57, -3.0, 3.57, 19.57)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="CROMA run, e.g. 2C070.")
    parser.add_argument("--traj-dir", type=Path, default=PROJECT_ROOT.parent / "trajectories_croma")
    parser.add_argument("--config", type=Path, help="Default: files/base_testing_<run>.json.")
    parser.add_argument("--mode", default="BASE_MODEL", choices=["BASE_MODEL", "V", "PVE"])
    parser.add_argument("--time-gap", type=float, help="Override normal_time_gap.")
    parser.add_argument("--desired-speed", type=float, help="Override normal_v_0.")
    parser.add_argument("--agent-buffer", type=float, help="Override agent_buffer.")
    parser.add_argument("--buffer-low", type=float, help="Override the low buffer anchor (V, PVE).")
    parser.add_argument("--v0-low", type=float, help="Override the low desired-speed anchor (V, PVE).")
    parser.add_argument("--strength-low", type=float,
                        help="Override the low neighbour-strength anchor (V, PVE).")
    parser.add_argument("--v0-high", type=float, help="Override the high desired-speed anchor (V, PVE).")
    parser.add_argument("--time-gap-low", type=float, help="Override the low time-gap anchor (V, PVE).")
    parser.add_argument("--time-gap-high", type=float, help="Override the high time-gap anchor (V, PVE).")
    parser.add_argument("--steepness", type=float, help="Override the steepness k of the mapping (V, PVE).")
    parser.add_argument("--a-ped", type=float, help="Override a_ped (static neighbour strength).")
    parser.add_argument("--width", type=float, help="Override the expectancy range w [m].")
    parser.add_argument("--payoff-k", type=float, help="Override the payoff steepness k_P.")
    parser.add_argument("--payoff-q0", type=float, help="Override the payoff inflection q_0.")
    parser.add_argument("--value-scale", type=float, help="Override the value scale alpha.")
    parser.add_argument("--expectancy-floor", type=float, help="Override the expectancy floor epsilon.")
    parser.add_argument("--min-value", type=float, help="Override the lower end of the value range.")
    parser.add_argument("--max-value", type=float, help="Override the upper end of the value range.")
    parser.add_argument("--uniform-value", action="store_true",
                        help="Give every agent the middle of the value range (V, PVE).")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--after-open", type=float, default=120.0)
    parser.add_argument("--output", type=Path, required=True, help="Trajectory sqlite to write.")
    return parser.parse_args()


def experimental_entries(path: Path) -> tuple[list[tuple[float, float, float]], float]:
    """(t, x, y) of every participant's first observation, and the door-opening time [s]."""
    df = pd.read_csv(path, sep="\t", names=["id", "frame", "x", "y", "z", "m"], comment="#")
    t0 = df["frame"].min()
    first = df.loc[df.groupby("id")["frame"].idxmin()]
    entries = sorted(((f - t0) / CROMA_FPS, x, y) for f, x, y in zip(first["frame"], first["x"], first["y"]))
    t_open = (df.loc[df["y"] >= DOOR_Y, "frame"].min() - t0) / CROMA_FPS
    return entries, float(t_open)


def load_config(args: argparse.Namespace, n_agents: int) -> dict:
    config = args.config or PROJECT_ROOT / "files" / f"base_testing_{args.run}.json"
    data = json.loads(config.read_text())
    data["simulation_parameters"]["number_agents"] = n_agents
    data["motivation_parameters"]["motivation_mode"] = args.mode
    data["motivation_parameters"]["seed"] = float(args.seed)
    if args.time_gap is not None:
        data["motivation_parameters"]["normal_time_gap"] = args.time_gap
    if args.desired_speed is not None:
        data["motivation_parameters"]["normal_v_0"] = args.desired_speed
    if args.agent_buffer is not None:
        data["motivation_parameters"]["agent_buffer"] = args.agent_buffer
    if args.buffer_low is not None:
        data["motivation_parameters"]["buffer_anchors"]["low"] = args.buffer_low
    if args.v0_low is not None:
        data["motivation_parameters"]["desired_speed_anchors"]["low"] = args.v0_low
    if args.strength_low is not None:
        data["motivation_parameters"]["strength_neighbor_repulsion_anchors"]["low"] = args.strength_low
    if args.v0_high is not None:
        data["motivation_parameters"]["desired_speed_anchors"]["high"] = args.v0_high
    if args.time_gap_low is not None:
        data["motivation_parameters"]["time_gap_anchors"]["low"] = args.time_gap_low
    if args.time_gap_high is not None:
        data["motivation_parameters"]["time_gap_anchors"]["high"] = args.time_gap_high
    if args.steepness is not None:
        data["motivation_parameters"]["steepness"] = args.steepness
    if args.a_ped is not None:
        data["velocity_init_parameters"]["a_ped"] = args.a_ped
    if args.width is not None:
        data["motivation_parameters"]["width"] = args.width
    if args.payoff_k is not None:
        data["motivation_parameters"]["payoff"]["k"] = args.payoff_k
    if args.payoff_q0 is not None:
        data["motivation_parameters"]["payoff"]["q0"] = args.payoff_q0
    if args.value_scale is not None:
        data["motivation_parameters"]["value_scale"] = args.value_scale
    if args.expectancy_floor is not None:
        data["motivation_parameters"]["expectancy_floor"] = args.expectancy_floor
    if args.min_value is not None:
        data["motivation_parameters"]["min_value"] = args.min_value
    if args.max_value is not None:
        data["motivation_parameters"]["max_value"] = args.max_value
    if args.uniform_value:
        set_uniform_value(data["motivation_parameters"])
    return data


def set_uniform_value(parameters: dict) -> None:
    """Collapse the value range to its middle, so that all agents share one value."""
    middle = 0.5 * (parameters["min_value"] + parameters["max_value"])
    parameters["min_value"] = parameters["max_value"] = middle


def free_spot(x: float, y: float, live: list[tuple[float, float]], region, min_dist: float) -> bool:
    if not region.contains(shapely.Point(x, y)):
        return False
    return all(np.hypot(x - px, y - py) > min_dist for px, py in live)


class Entrances:
    """Adds experimental entrants to the simulation once their time has come."""

    def __init__(self, simulation, template, entries, region, radius, rng):
        self.simulation = simulation
        self.template = template
        self.pending = list(entries)
        self.region = region
        self.min_dist = 2 * radius + FREE_SPACING
        self.rng = rng
        self.next_id = 1
        self.dropped = 0

    def add_due(self, now: float) -> None:
        live = [tuple(a.position) for a in self.simulation.agents()]
        still = []
        for t0, x, y in self.pending:
            if t0 > now:
                still.append((t0, x, y))
                continue
            placed = self.try_place(x, y, live)
            if placed is None and now - t0 <= GIVE_UP_S:
                still.append((t0, x, y))
            elif placed is None:
                self.dropped += 1
        self.pending = still

    def try_place(self, x: float, y: float, live: list) -> tuple[float, float] | None:
        for _ in range(20):  # nudge until the spot is free of walls and agents
            if free_spot(x, y, live, self.region, self.min_dist):
                self.template.position = (x, y)
                agent_id = self.simulation.add_agent(self.template)
                if agent_id != self.next_id:
                    raise RuntimeError(f"Expected agent id {self.next_id}, got {agent_id}")
                self.next_id += 1
                live.append((x, y))
                return x, y
            x, y = x + self.rng.normal(0, 0.1), y + self.rng.normal(0, 0.1)
        return None


def run(args: argparse.Namespace) -> dict:
    entries, t_open = experimental_entries(next(args.traj_dir.glob(f"{args.run}_*_Combined.txt")))
    data = load_config(args, len(entries))
    dt = sim_mod.parse_time_step(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.unlink(missing_ok=True)
    simulation, geometry_open = sim_mod.init_simulation(
        data, dt, sim_mod.parse_fps(data), args.output, from_file=True,
    )
    templates, _ = sim_mod.create_agent_parameters(data, simulation)
    radius = data["velocity_init_parameters"]["radius"]
    # entrants appear near y = -1 m, far from the door; inside CORRIDOR the
    # geometry has no obstacles
    region = CORRIDOR.buffer(-(radius + 0.03))
    ids = list(range(1, len(entries) + 1))
    model = sim_mod.init_motivation_model(data, ids, [(x, y) for _, x, y in entries])
    door = (0.5 * (model.door_point1[0] + model.door_point2[0]),
            0.5 * (model.door_point1[1] + model.door_point2[1]))
    entrances = Entrances(simulation, templates[0], entries, region, radius,
                          np.random.default_rng(args.seed))
    every_nth = data["simulation_parameters"]["fps"]
    open_iteration = round(t_open / dt)
    end_time = t_open + args.after_open
    door_open = False
    while simulation.elapsed_time() < end_time:
        if entrances.pending:
            entrances.add_due(simulation.elapsed_time())
        if not door_open and simulation.iteration_count() >= open_iteration:
            simulation.switch_geometry(geometry_open)
            door_open = True
        if door_open and not entrances.pending and simulation.agent_count() == 0:
            break
        positions = {a.id: tuple(a.position) for a in simulation.agents()}
        model.motivation_strategy.update_payoff_cache(
            iteration_count=simulation.iteration_count(),
            agent_positions=positions,
            number_agents_in_simulation=simulation.agent_count(),
        )
        if simulation.iteration_count() % every_nth == 0:
            for agent in simulation.agents():
                sim_mod.process_agent(agent, door, simulation, model, None, 0, 0, data)
        simulation.iterate()
    record = {
        "run": args.run, "mode": args.mode, "seed": args.seed,
        "model": "MotivationCollisionFreeSpeedModel",
        "time_gap": data["motivation_parameters"]["normal_time_gap"],
        "desired_speed": data["motivation_parameters"]["normal_v_0"],
        "agent_buffer": data["motivation_parameters"]["agent_buffer"],
        "buffer_low": data["motivation_parameters"]["buffer_anchors"]["low"],
        "v0_low": data["motivation_parameters"]["desired_speed_anchors"]["low"],
        "strength_low": data["motivation_parameters"]["strength_neighbor_repulsion_anchors"]["low"],
        "v0_high": data["motivation_parameters"]["desired_speed_anchors"]["high"],
        "time_gap_low": data["motivation_parameters"]["time_gap_anchors"]["low"],
        "time_gap_high": data["motivation_parameters"]["time_gap_anchors"]["high"],
        "a_ped": data["velocity_init_parameters"]["a_ped"],
        "width": data["motivation_parameters"]["width"],
        "payoff_k": data["motivation_parameters"]["payoff"]["k"],
        "payoff_q0": data["motivation_parameters"]["payoff"]["q0"],
        "value_scale": data["motivation_parameters"].get("value_scale"),
        "expectancy_floor": data["motivation_parameters"].get("expectancy_floor"),
        "min_value": data["motivation_parameters"]["min_value"],
        "max_value": data["motivation_parameters"]["max_value"],
        "entries": len(entries), "added": entrances.next_id - 1, "dropped": entrances.dropped,
        "door_open_s": t_open, "end_s": simulation.elapsed_time(),
        "remaining": simulation.agent_count(),
    }
    simulation.close()
    return record


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    args = parse_args()
    record = run(args)
    args.output.with_suffix(".json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
