"""Grid preprocessing: coarsen a map, and snap endpoints out of obstacles.

Two everyday reasons a plan fails or takes too long, handled before the search:

* **The map is huge.** A Nav2 costmap at 0.05 m per cell has 400 cells per
  metre; planning on it is slow and mostly redundant. :func:`downsample`
  coarsens it by an integer factor, conservatively, so a coarse plan is still
  collision-free on the fine map.
* **The endpoint is blocked.** Inflating for the robot radius, or a costmap
  update, can swallow the start or goal: the planner then answers
  ``START_INVALID``/``GOAL_INVALID`` even though a free cell is one step away.
  :func:`nearest_free` finds that cell.

Both helpers keep ``resolution`` and ``origin`` consistent with the cell
indices, so :mod:`gridplan.ros` conversions and world distances stay correct.
"""

from __future__ import annotations

import math
import operator
from collections import deque

import numpy as np

from gridplan.grid import Cell, Connectivity, OccupancyGrid, adjacent_cells


def downsample(grid: OccupancyGrid, factor: int) -> OccupancyGrid:
    """Coarsen ``grid`` by an integer ``factor``: one new cell covers factor x factor old ones.

    The coarse cell is an obstacle if **any** cell it covers is one (a coarse
    path is then also collision-free on the fine map), and its traversal cost is
    the maximum of the covered cells. The world origin (the outer corner of cell
    ``(0, 0)``) is kept and the resolution is multiplied by ``factor``, so cell
    indices still describe the same world area.

    Rows/columns that do not fill a whole block are padded as free. The padding
    sits past the fine map's last row/column, so no in-bounds obstacle can be
    lost; it only keeps the reshape rectangular.

    Args:
        grid: The fine map.
        factor: Old cells per side of a new cell; ``1`` returns the grid unchanged.

    Returns:
        The coarse grid.

    Raises:
        ValueError: If ``factor`` is not an integer >= 1.
    """
    try:
        factor = operator.index(factor)
    except TypeError as exc:
        raise ValueError(f"factor must be an integer >= 1, got {factor!r}") from exc
    if factor < 1:
        raise ValueError(f"factor must be an integer >= 1, got {factor}")
    if factor == 1:
        return grid
    rows, cols = grid.shape
    block_rows = math.ceil(rows / factor)
    block_cols = math.ceil(cols / factor)
    padded_rows, padded_cols = block_rows * factor, block_cols * factor
    occupied = np.zeros((padded_rows, padded_cols), dtype=bool)
    occupied[:rows, :cols] = grid.occupied
    coarse_occupied: np.ndarray = np.asarray(
        occupied.reshape(block_rows, factor, block_cols, factor).any(axis=(1, 3)), dtype=bool
    )
    costs = None
    if grid.costs is not None:
        padded_costs = np.zeros((padded_rows, padded_cols))
        padded_costs[:rows, :cols] = grid.costs
        costs = padded_costs.reshape(block_rows, factor, block_cols, factor).max(axis=(1, 3))
    return OccupancyGrid(
        coarse_occupied,
        resolution=grid.resolution * factor,
        origin=grid.origin,
        costs=costs,
        cost_weight=grid.cost_weight,
    )


def nearest_free(
    grid: OccupancyGrid,
    cell: Cell,
    *,
    connectivity: Connectivity = Connectivity.EIGHT,
    max_distance: float | None = None,
) -> Cell | None:
    """The free cell nearest (in metres) to ``cell``, or ``None`` if there is none nearby.

    Breadth-first over the grid, keeping the free cell with the smallest
    straight-line distance to ``cell``; ties go to the smaller ``(row, col)``,
    so the answer is deterministic. A cell that is already free is returned
    unchanged. This is what makes an inflated start/goal usable again: snap it
    with ``nearest_free`` and plan from there.

    Args:
        grid: The map.
        cell: The (possibly blocked) cell to start from.
        connectivity: Move set used to walk the grid.
        max_distance: Optional limit in metres. ``None`` searches the whole grid.

    Returns:
        The nearest free cell, or ``None`` when every reachable free cell is
        farther than ``max_distance``.

    Raises:
        ValueError: If ``grid`` is not 2D, ``cell`` is outside it, or
            ``max_distance`` is not positive and finite.
    """
    if len(grid.shape) != 2:
        raise ValueError("nearest_free supports 2D grids only")
    try:
        start = (operator.index(cell[0]), operator.index(cell[1]))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"cell {cell!r} is not a cell of two integers") from exc
    if not grid.in_bounds(start):
        raise ValueError(f"{start} is outside the grid of shape {grid.shape}")
    if max_distance is not None and not (math.isfinite(max_distance) and max_distance > 0):
        raise ValueError(f"max_distance must be positive and finite, got {max_distance}")
    if grid.is_free(start):
        return start

    # Euclidean distance is at least one cell per move, so this bounds the walk.
    limit = None if max_distance is None else math.ceil(max_distance / grid.resolution)
    best: Cell | None = None
    best_distance = math.inf
    seen = {start}
    frontier: deque[tuple[Cell, int]] = deque([(start, 0)])
    while frontier:
        current, steps = frontier.popleft()
        if grid.is_free(current):
            distance = math.dist(start, current) * grid.resolution
            if distance < best_distance:
                best, best_distance = current, distance
            elif best is not None and distance == best_distance and current < best:
                best = current
        if limit is not None and steps >= limit:
            continue
        if best is not None and (steps + 1) * grid.resolution > best_distance:
            continue  # every cell from here on is at least this far away
        for neighbor in adjacent_cells(grid.shape, current, connectivity):
            if neighbor not in seen:
                seen.add(neighbor)
                frontier.append((neighbor, steps + 1))
    if best is None:
        return None
    if max_distance is not None and best_distance > max_distance + 1e-9:
        return None  # only free cells beyond the caller's limit exist
    return best
