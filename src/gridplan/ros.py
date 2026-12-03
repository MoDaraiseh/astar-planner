"""ROS 2 adapter: ``nav_msgs/OccupancyGrid`` in, ``nav_msgs/Path`` out.

Conversions only, no ROS node (that is :mod:`gridplan.ros_node`). Reading a map
works on any object shaped like the message, so it can be used and tested
without ROS installed. Building a ``nav_msgs/Path`` imports the ROS message
packages, which come from a ROS 2 installation (``source /opt/ros/<distro>/setup.bash``),
not from pip.

Conventions (REP 103 / ``nav_msgs/OccupancyGrid``):

* ``data`` is row-major starting at the map origin: index ``x + y * width``,
  where x points right and **y points up** in the map frame. So grid row = y
  index and grid column = x index. (Our matplotlib plots put row 0 at the
  *top*, so maps appear vertically flipped compared with RViz; planning is
  unaffected.)
* Cell values: ``-1`` unknown, ``0..100`` occupancy probability in percent.
* ``info.origin`` is the world pose of the *outer corner* of cell (0, 0). Cell
  centres are therefore at ``origin + (index + 0.5) * resolution``. Rotated
  map origins are not supported.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from gridplan.grid import Cell, OccupancyGrid

UNKNOWN = -1


def grid_from_msg(
    msg: Any,
    *,
    occupied_threshold: int = 50,
    unknown_is_occupied: bool = True,
    cost_weight: float = 0.0,
) -> OccupancyGrid:
    """Convert a ``nav_msgs/OccupancyGrid`` message to an :class:`OccupancyGrid`.

    Args:
        msg: The message (or any object with the same fields).
        occupied_threshold: Cells with probability ``>=`` this (0..100) are obstacles.
        unknown_is_occupied: Whether unknown cells (-1) count as obstacles. True
            is the safe default: never plan through space nobody has seen.
        cost_weight: If > 0, cells below the threshold keep their value as a
            traversal cost (``value / 100``; unknown counts as 1), weighted by this
            (see :meth:`OccupancyGrid.with_costs`). On a Nav2 costmap this uses the
            inflation gradient, so paths keep away from obstacles where they can.

    Raises:
        ValueError: On inconsistent sizes, a non-positive resolution, or a
            rotated map origin.
    """
    info = msg.info
    width, height = int(info.width), int(info.height)
    if width <= 0 or height <= 0:
        raise ValueError(f"map must have a positive width and height, got {width} x {height}")
    data = np.asarray(msg.data, dtype=np.int16)
    if data.size != width * height:
        raise ValueError(f"map data has {data.size} cells, expected {width} x {height}")
    if _yaw(info.origin.orientation) != 0.0:
        raise ValueError("rotated map origins are not supported")
    values = data.reshape(height, width)  # [y][x] -> [row][col]
    occupied = values >= occupied_threshold
    if unknown_is_occupied:
        occupied |= values == UNKNOWN
    origin = (float(info.origin.position.x), float(info.origin.position.y))
    grid = OccupancyGrid(occupied, resolution=float(info.resolution), origin=origin)
    if cost_weight > 0:
        costs = np.where(values == UNKNOWN, 100, np.clip(values, 0, 100)) / 100.0
        grid = grid.with_costs(costs, cost_weight)
    return grid


def world_to_cell(grid: OccupancyGrid, x: float, y: float) -> Cell:
    """The cell containing world point ``(x, y)`` (metres, map frame).

    Raises:
        ValueError: If the point is outside the map.
    """
    col = math.floor((x - grid.origin[0]) / grid.resolution)
    row = math.floor((y - grid.origin[1]) / grid.resolution)
    if not grid.in_bounds((row, col)):
        raise ValueError(f"point ({x}, {y}) is outside the map")
    return row, col


def cell_to_world(grid: OccupancyGrid, cell: Cell) -> tuple[float, float]:
    """World ``(x, y)`` of the centre of ``cell``."""
    row, col = cell
    return (
        grid.origin[0] + (col + 0.5) * grid.resolution,
        grid.origin[1] + (row + 0.5) * grid.resolution,
    )


def path_to_poses(
    grid: OccupancyGrid, path: Sequence[Cell], *, spacing: float | None = None
) -> list[tuple[float, float, float]]:
    """World ``(x, y, yaw)`` for each cell of ``path``.

    Each pose faces the next one; the last pose keeps the previous heading (a
    single-cell path faces along +x).

    Args:
        grid: The grid the path was planned on (for resolution and origin).
        path: Cells or waypoints, e.g. from a planner or
            :func:`gridplan.smoothing.smooth_path`.
        spacing: If given, extra poses are inserted so consecutive poses are at
            most ``spacing`` metres apart along the path (endpoints included).
            Use it for controllers that need a dense path: waypoint spacing is
            otherwise one cell, or whatever smoothing produced.

    Raises:
        ValueError: If ``spacing`` is not positive and finite, or a cell is
            outside the grid.
    """
    if spacing is not None and not (math.isfinite(spacing) and spacing > 0):
        raise ValueError(f"spacing must be positive and finite, got {spacing}")
    for cell in path:
        if not grid.in_bounds(cell):
            raise ValueError(f"{cell} is outside the grid of shape {grid.shape}")
    points = [cell_to_world(grid, cell) for cell in path]
    if spacing is not None:
        points = _densify(points, spacing)
    poses = []
    yaw = 0.0
    for i, (x, y) in enumerate(points):
        if i + 1 < len(points):
            nx, ny = points[i + 1]
            yaw = math.atan2(ny - y, nx - x)
        poses.append((x, y, yaw))
    return poses


def _densify(points: list[tuple[float, float]], spacing: float) -> list[tuple[float, float]]:
    """Insert points so consecutive points are at most ``spacing`` metres apart."""
    if len(points) <= 1:
        return points
    dense = [points[0]]
    for (x0, y0), (x1, y1) in itertools.pairwise(points):
        length = math.hypot(x1 - x0, y1 - y0)
        if length == 0.0:
            continue  # repeated waypoint: nothing to interpolate
        steps = math.ceil(length / spacing)
        for step in range(1, steps):
            t = step / steps
            dense.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
        dense.append((x1, y1))
    return dense


def yaw_to_quaternion(yaw: float) -> tuple[float, float, float, float]:
    """Quaternion ``(x, y, z, w)`` for a rotation of ``yaw`` radians about z."""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def path_to_msg(
    grid: OccupancyGrid,
    path: Sequence[Cell],
    *,
    frame_id: str = "map",
    stamp: Any = None,
    spacing: float | None = None,
) -> Any:
    """Build a ``nav_msgs/Path`` for ``path``.

    Args:
        grid: The grid the path was planned on (for resolution and origin).
        path: Cells or waypoints from a planner.
        frame_id: Frame of the poses, normally the map's frame.
        stamp: Optional ``builtin_interfaces/Time`` for the headers.
        spacing: Optional pose spacing in metres (see :func:`path_to_poses`).

    Raises:
        ImportError: If the ROS 2 message packages are not available.
        ValueError: If ``spacing`` is invalid or a cell is outside the grid.
    """
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Path

    msg = Path()
    _fill_header(msg.header, frame_id, stamp)
    for x, y, yaw in path_to_poses(grid, path, spacing=spacing):
        pose = PoseStamped()
        _fill_header(pose.header, frame_id, stamp)
        pose.pose.position.x, pose.pose.position.y = x, y
        q = pose.pose.orientation
        q.x, q.y, q.z, q.w = yaw_to_quaternion(yaw)
        msg.poses.append(pose)
    return msg


def _fill_header(header: Any, frame_id: str, stamp: Any) -> None:
    header.frame_id = frame_id
    if stamp is not None:
        header.stamp = stamp


def _yaw(q: Any) -> float:
    """Yaw of a quaternion (assumed to be a pure rotation about z), rounded to 1e-9."""
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    return round(yaw, 9) + 0.0  # + 0.0 turns -0.0 into 0.0
