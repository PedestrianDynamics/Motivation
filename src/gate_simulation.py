"""Motivation model runs on JuPedSim 2.0 with a gate that opens during the run.

JuPedSim 2.0 cannot change the geometry of a simulation. GateSimulation
therefore moves all agents, with their full state, to a second simulation
when the gate opens. Agent ids, iteration count and output continue.

Agents are steered along the shortest path to the centre of their exit and
are removed inside the exit polygon. Trajectories are written in the
JuPedSim 1.x sqlite layout, which PedPy reads.
"""

from __future__ import annotations

import pathlib
import sqlite3
from dataclasses import dataclass, field
from typing import Any, TypeAlias

import jupedsim as jps
import pandas as pd
import pedpy
import shapely

Point: TypeAlias = tuple[float, float]

STATE_FIELDS = (
    "orientation",
    "strength_neighbor_repulsion",
    "range_neighbor_repulsion",
    "strength_geometry_repulsion",
    "range_geometry_repulsion",
    "range_x_scale",
    "range_y_scale",
    "theta_max_upper_bound",
    "agent_buffer",
    "time_gap",
    "desired_speed",
    "radius",
    "heading_angle",
)
# Agents in a dense crowd may overlap, which add_agent rejects. They are
# placed with this radius and get their own back once all are in.
PLACEMENT_RADIUS = 1e-3


@dataclass
class AgentParameters:
    """Model parameters of an agent and the exit it heads for."""

    exit_id: int
    model: dict[str, Any]
    position: Point = (0.0, 0.0)


@dataclass
class Agent:
    """Agent of a GateSimulation; its id does not change when the gate opens."""

    id: int
    position: Point
    handle: jps.Agent = field(repr=False)

    @property
    def model(self) -> Any:
        """Model state of the agent, readable and writable."""
        return self.handle.state


class TrajectoryFile:
    """Collects trajectories and writes them on close()."""

    def __init__(self, path: pathlib.Path, fps: float) -> None:
        """Write to path; fps is the frame rate of the stored frames."""
        self.path = pathlib.Path(path)
        self.fps = fps
        self.rows: list[tuple[float, ...]] = []
        self.frames: list[tuple[int, int]] = []
        self.geometries: list[str] = []

    def close(self) -> None:
        """Write the file, replacing an existing one."""
        self.path.unlink(missing_ok=True)
        con = sqlite3.connect(self.path)
        with con:
            con.execute(
                "CREATE TABLE trajectory_data (frame INTEGER, id INTEGER,"
                " pos_x REAL, pos_y REAL, ori_x REAL, ori_y REAL)"
            )
            con.execute("CREATE TABLE metadata (key TEXT UNIQUE, value TEXT)")
            con.execute("CREATE TABLE geometry (hash INTEGER UNIQUE, wkt TEXT)")
            con.execute("CREATE TABLE frame_data (frame INTEGER, geometry_hash INTEGER)")
            con.executemany(
                "INSERT INTO metadata VALUES (?, ?)",
                [("version", "2"), ("fps", str(self.fps))],
            )
            con.executemany(
                "INSERT INTO geometry VALUES (?, ?)", enumerate(self.geometries)
            )
            con.executemany("INSERT INTO frame_data VALUES (?, ?)", self.frames)
            con.executemany(
                "INSERT INTO trajectory_data VALUES (?, ?, ?, ?, ?, ?)", self.rows
            )
            con.execute("CREATE INDEX frame_id_idx ON trajectory_data (frame, id)")
        con.close()


class GateSimulation:
    """Simulation of the motivation model whose geometry can be switched."""

    def __init__(
        self,
        geometry: shapely.Polygon,
        dt: float,
        output_file: pathlib.Path,
        every_nth_frame: int,
        gate: Point | None = None,
    ) -> None:
        """Agents head for gate while their exit is outside the geometry."""
        self._dt = dt
        self._every_nth = every_nth_frame
        self._gate = gate
        self._writer = TrajectoryFile(output_file, 1 / dt / every_nth_frame)
        self._exits: list[shapely.Polygon] = []
        self._exit_of: dict[int, int] = {}
        self._iteration = 0
        self._next_id = 1
        self._build(geometry)

    def _build(self, geometry: shapely.Polygon) -> None:
        builder = jps.GeometryBuilder()
        self._geometry = geometry
        self._region = builder.add_region(polygon=geometry, height=0.0)
        self._simulation = jps.Simulation(
            model=jps.MotivationCollisionFreeSpeedModel(),
            geometry=builder.build(),
            dt=self._dt,
        )
        self._ids: dict[int, int] = {}
        self._leaving: list[int] = []
        self._writer.geometries.append(geometry.wkt)

    def _goal(self, exit_id: int) -> jps.Location:
        centre = self._exits[exit_id].centroid
        if self._geometry.contains(centre):
            return self._region.at(centre.x, centre.y)
        if self._gate is None:
            raise ValueError(f"exit {exit_id} is outside the geometry")
        return self._region.at(*self._gate)

    def _add(self, position: Point, agent_id: int, state: Any) -> jps.Agent:
        handle = self._simulation.add_agent(
            self._region.at(*position),
            steer_to=self._goal(self._exit_of[agent_id]),
            state=state,
        )
        self._ids[handle.id] = agent_id
        return handle

    def add_exit_stage(self, polygon: list[Point] | shapely.Polygon) -> int:
        """Add an exit and return its id."""
        self._exits.append(shapely.Polygon(polygon))
        return len(self._exits) - 1

    def add_agent(self, parameters: AgentParameters) -> int:
        """Add an agent and return its id; ids count from 1."""
        agent_id = self._next_id
        self._exit_of[agent_id] = parameters.exit_id
        state = jps.MotivationCollisionFreeSpeedModelState(**parameters.model)
        self._add(parameters.position, agent_id, state)
        self._next_id += 1
        return agent_id

    def switch_geometry(self, geometry: shapely.Polygon) -> None:
        """Continue with all agents in another geometry."""
        agents = sorted(self.agents(), key=lambda a: a.id)
        states = [{f: getattr(a.model, f) for f in STATE_FIELDS} for a in agents]
        self._build(geometry)
        placed = []
        for agent, values in zip(agents, states):
            state = jps.MotivationCollisionFreeSpeedModelState(
                **{**values, "radius": PLACEMENT_RADIUS}
            )
            placed.append(self._add(agent.position, agent.id, state))
        for handle, values in zip(placed, states):
            handle.state.radius = values["radius"]

    def agents(self) -> list[Agent]:
        """All agents in the simulation."""
        return [
            Agent(self._ids[a.id], a.location.xy, a) for a in self._simulation.agents()
        ]

    def agent_count(self) -> int:
        """Number of agents in the simulation."""
        return int(self._simulation.agent_count())

    def iteration_count(self) -> int:
        """Number of iterations since the start, across geometries."""
        return self._iteration

    def elapsed_time(self) -> float:
        """Simulated time since the start [s], across geometries."""
        return self._iteration * self._dt

    def iterate(self) -> None:
        """Advance by one time step and record every nth one."""
        if self._iteration == 0:
            self._record()
        self._remove_arrived()
        self._simulation.iterate()
        self._iteration += 1
        self._record()

    def close(self) -> None:
        """Write the trajectory file."""
        self._writer.close()

    def _remove_arrived(self) -> None:
        """Remove agents one step after they were first seen in their exit."""
        ids, xyz, _ = self._simulation.agent_locations()
        arrived = [
            int(i)
            for i, p in zip(ids, xyz)
            if shapely.contains_xy(self._exits[self._exit_of[self._ids[int(i)]]], p[0], p[1])
        ]
        for handle_id in set(self._leaving) & {int(i) for i in ids}:
            self._simulation.mark_agent_for_removal(self._simulation.agent(handle_id))
        self._leaving = [i for i in arrived if i not in self._leaving]

    def _record(self) -> None:
        if self._iteration % self._every_nth != 0:
            return
        frame = self._iteration // self._every_nth
        self._writer.frames.append((frame, len(self._writer.geometries) - 1))
        self._writer.rows += [
            (frame, a.id, *a.position, *a.model.orientation) for a in self.agents()
        ]


def read_sqlite_file(
    trajectory_file: str | pathlib.Path,
) -> tuple[pedpy.TrajectoryData, pedpy.WalkableArea]:
    """Trajectories and first geometry of a file in the JuPedSim 1.x layout."""
    with sqlite3.connect(trajectory_file) as con:
        data = pd.read_sql_query(
            "select frame, id, pos_x as x, pos_y as y, ori_x as ox, ori_y as oy"
            " from trajectory_data",
            con,
        )
        fps = con.execute("select value from metadata where key = 'fps'").fetchone()[0]
        wkt = con.execute("select wkt from geometry").fetchone()[0]
    return pedpy.TrajectoryData(data=data, frame_rate=float(fps)), pedpy.WalkableArea(wkt)
