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

import math

import numpy as np
from numpy.typing import NDArray

from gridplan.grid import OccupancyGrid


def inflate(
    grid: OccupancyGrid,
    robot_radius: float,
    *,
    border_is_obstacle: bool = False,
    along_segments: bool = False,
) -> OccupancyGrid:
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
    radius_cells = robot_radius / grid.resolution
    if along_segments:
        radius_cells += HALF_CELL_DIAGONAL
    footprint = inflation_footprint(radius_cells)
    occupied = _dilate(grid.occupied, footprint, pad_value=border_is_obstacle)
    return grid.with_occupied(occupied)  # keeps resolution, origin and costs


HALF_CELL_DIAGONAL = math.sqrt(2.0) / 2.0
"""Furthest any point of a cell is from its centre, in cells."""


def inflation_footprint(radius_cells: float) -> NDArray[np.bool_]:
    """Offsets from an obstacle that a robot of this radius (in cells) cannot occupy.

    Returns a square boolean kernel of odd size, centred on the obstacle cell.
    ``kernel[k + dr, k + dc]`` is True if a robot centred at offset ``(dr, dc)``
    would overlap the obstacle (``k`` is the kernel's half-width).
    """
    if radius_cells < 0:
        raise ValueError(f"radius_cells must be non-negative, got {radius_cells}")
    half = math.ceil(radius_cells + 0.5)  # beyond this offset even the nearest edge is too far
    offsets = np.arange(-half, half + 1)
    d_row, d_col = np.meshgrid(offsets, offsets, indexing="ij")
    gap_row = np.maximum(np.abs(d_row) - 0.5, 0.0)
    gap_col = np.maximum(np.abs(d_col) - 0.5, 0.0)
    footprint = np.hypot(gap_row, gap_col) < radius_cells
    footprint[half, half] = True  # an obstacle always blocks its own cell
    return footprint


def obstacle_distance(grid: OccupancyGrid, max_distance: float) -> NDArray[np.floating]:
    """Distance in metres from each cell centre to the nearest obstacle cell's edge.

    Uses the same geometry as :func:`inflate` (obstacles are whole squares).
    Obstacle cells get 0; cells farther than ``max_distance`` get ``inf``.
    Cost is O(cells x offsets within max_distance), like inflation.
    """
    if max_distance < 0:
        raise ValueError(f"max_distance must be non-negative, got {max_distance}")
    radius_cells = max_distance / grid.resolution
    half = math.ceil(radius_cells + 0.5)
    rows, cols = grid.shape
    padded = np.pad(grid.occupied, half, constant_values=False)
    distance = np.full(grid.shape, np.inf)
    for d_row in range(-half, half + 1):
        for d_col in range(-half, half + 1):
            gap = math.hypot(max(abs(d_row) - 0.5, 0.0), max(abs(d_col) - 0.5, 0.0))
            if gap > radius_cells:
                continue
            shifted = padded[half + d_row : half + d_row + rows, half + d_col : half + d_col + cols]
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

    Cost is O(cells x footprint offsets), fine for typical robot radii. (A
    distance transform would be O(cells) regardless of radius, but needs scipy.)
    """
    half = footprint.shape[0] // 2
    padded = np.pad(occupied, half, constant_values=pad_value)
    rows, cols = occupied.shape
    result = np.zeros_like(occupied)
    for d_row, d_col in np.argwhere(footprint) - half:
        # Cell (r, c) is blocked if there is an obstacle at (r + d_row, c + d_col).
        result |= padded[half + d_row : half + d_row + rows, half + d_col : half + d_col + cols]
    return result
