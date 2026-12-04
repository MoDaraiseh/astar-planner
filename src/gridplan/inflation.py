"""Obstacle inflation: plan for a round robot as if it were a point.

A grid planner treats the robot as a point at a cell centre. A real robot of
radius ``r`` collides wherever its body would overlap an obstacle. Inflation
grows every obstacle by ``r`` (the configuration-space trick): afterwards, a cell
is free only if a robot centred there would touch nothing, so the point-robot
planners can be used unchanged.

Collision model:

* Obstacles are whole cells (squares of side 1 cell), not points.
* The robot is a disk centred on a cell centre.
* A cell is blocked if the distance from its centre to the *nearest point* of
  any obstacle square is **strictly less than** the radius (just touching is
  allowed).

For an obstacle offset by ``(dr, dc)`` cells, that nearest-point distance is
``hypot(max(|dr| - 0.5, 0), max(|dc| - 0.5, 0))``. A consequence: any robot with
radius <= 0.5 cells fits in a single free cell, so no inflation happens.
"""

from __future__ import annotations

import itertools
import math
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray

from gridplan.grid import OccupancyGrid
from gridplan.grid3d import VoxelGrid

GridT = TypeVar("GridT", OccupancyGrid, VoxelGrid)


def inflate(
    grid: GridT,
    robot_radius: float,
    *,
    border_is_obstacle: bool = False,
    along_segments: bool = False,
) -> GridT:
    """Return a new grid with every obstacle grown by ``robot_radius``.

    Plain inflation guarantees the clearance at cell *centres*, which is what grid
    paths visit. A straight segment (from :func:`gridplan.smoothing.smooth_path` or
    Theta*) also passes through other points of the cells it crosses, up to half a
    cell diagonal (``sqrt(2) / 2`` cells) from their centres. With
    ``along_segments=True`` obstacles grow by that much extra, so **every point**
    of any path whose segments cross only free cells keeps ``robot_radius`` of
    clearance: distance to the nearest obstacle changes by at most 1 m per metre
    moved, and no point of a cell is further than ``sqrt(2) / 2`` cells from its
    centre.

    Args:
        grid: The original map. It is not modified.
        robot_radius: Robot radius in metres; converted to cells with
            ``grid.resolution`` (metres per cell).
        border_is_obstacle: Treat the area outside the map as an obstacle, so the
            robot also keeps its distance from the map edge.
        along_segments: Guarantee the clearance along straight segments too, at
            the cost of blocking slightly more space (see above).

    Returns:
        The inflated grid, with the same ``resolution``, ``origin`` and costs.

    Raises:
        ValueError: If ``robot_radius`` is negative.
    """
    if robot_radius < 0:
        raise ValueError(f"robot_radius must be non-negative, got {robot_radius}")
    dims = grid.occupied.ndim
    radius_cells = robot_radius / grid.resolution
    if along_segments:
        radius_cells += math.sqrt(dims) / 2.0  # furthest a point of a cell is from its centre
    footprint = inflation_footprint(radius_cells, dims)
    occupied = _dilate(grid.occupied, footprint, pad_value=border_is_obstacle)
    return grid.with_occupied(occupied)  # keeps resolution, origin and costs


HALF_CELL_DIAGONAL = math.sqrt(2.0) / 2.0
"""Furthest any point of a 2D cell is from its centre, in cells (``sqrt(3) / 2`` in 3D)."""


def inflation_footprint(radius_cells: float, dims: int = 2) -> NDArray[np.bool_]:
    """Offsets from an obstacle that a robot of this radius (in cells) cannot occupy.

    Returns a square (2D) or cubic (3D) boolean kernel of odd size, centred on the
    obstacle cell: ``kernel[k + d0, k + d1, ...]`` is True if a robot centred at
    offset ``(d0, d1, ...)`` would overlap the obstacle (``k`` is the half-width).
    """
    if radius_cells < 0:
        raise ValueError(f"radius_cells must be non-negative, got {radius_cells}")
    half = math.ceil(radius_cells + 0.5)  # beyond this offset even the nearest edge is too far
    offsets = np.arange(-half, half + 1)
    axes = np.meshgrid(*([offsets] * dims), indexing="ij")
    gaps = [np.maximum(np.abs(axis) - 0.5, 0.0) for axis in axes]
    footprint = np.sqrt(sum(g * g for g in gaps)) < radius_cells
    footprint[(half,) * dims] = True  # an obstacle always blocks its own cell
    return footprint


def obstacle_distance(grid: OccupancyGrid | VoxelGrid, max_distance: float) -> NDArray[np.floating]:
    """Distance in metres from each cell centre to the nearest obstacle cell's edge.

    Uses the same geometry as :func:`inflate` (obstacles are whole squares).
    Obstacle cells get 0; cells farther than ``max_distance`` get ``inf``.
    Cost is O(cells x offsets within max_distance), like inflation.
    """
    if max_distance < 0:
        raise ValueError(f"max_distance must be non-negative, got {max_distance}")
    radius_cells = max_distance / grid.resolution
    half = math.ceil(radius_cells + 0.5)
    padded = np.pad(grid.occupied, half, constant_values=False)
    distance = np.full(grid.shape, np.inf)
    for offset in itertools.product(range(-half, half + 1), repeat=grid.occupied.ndim):
        gap = math.sqrt(sum(max(abs(d) - 0.5, 0.0) ** 2 for d in offset))
        if gap > radius_cells:
            continue
        shifted = padded[_shifted_window(half, offset, grid.shape)]
        np.minimum(distance, np.where(shifted, gap, np.inf), out=distance)
    distance[grid.occupied] = 0.0
    return distance * grid.resolution


def proximity_costs(
    grid: OccupancyGrid, radius: float, *, decay: float = 3.0
) -> NDArray[np.floating]:
    """Per-cell costs in ``[0, 1]`` that grow near obstacles, for :meth:`OccupancyGrid.with_costs`.

    Like Nav2's inflation layer: a cell touching an obstacle gets 1, the cost
    falls off as ``exp(-decay * distance / radius)``, and cells farther than
    ``radius`` metres from any obstacle get 0.

    Args:
        grid: The map.
        radius: How far (metres) obstacles cast a cost.
        decay: How quickly the cost falls off within that radius.
    """
    if radius <= 0:
        raise ValueError(f"radius must be positive, got {radius}")
    if decay < 0:
        raise ValueError(f"decay must be non-negative, got {decay}")
    distance = obstacle_distance(grid, radius)
    costs = np.exp(-decay * distance / radius)  # exp(-inf) = 0 beyond the radius
    costs[distance > radius] = 0.0
    return costs


def _dilate(
    occupied: NDArray[np.bool_], footprint: NDArray[np.bool_], *, pad_value: bool
) -> NDArray[np.bool_]:
    """Binary dilation: OR together copies of ``occupied`` shifted by each footprint offset.

    Works in 2D and 3D. Cost is O(cells x footprint offsets), fine for typical robot
    radii. (A distance transform would be O(cells) regardless of radius, but needs
    scipy.)
    """
    half = footprint.shape[0] // 2
    padded = np.pad(occupied, half, constant_values=pad_value)
    result = np.zeros_like(occupied)
    for offset in np.argwhere(footprint) - half:
        # A cell is blocked if there is an obstacle at cell + offset.
        result |= padded[_shifted_window(half, tuple(int(d) for d in offset), occupied.shape)]
    return result


def _shifted_window(
    half: int, offset: tuple[int, ...], shape: tuple[int, ...]
) -> tuple[slice, ...]:
    """Slices into an array padded by ``half`` that line cell ``x`` up with ``x + offset``."""
    return tuple(slice(half + d, half + d + n) for d, n in zip(offset, shape, strict=True))
