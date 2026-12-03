"""Path smoothing by line-of-sight shortcutting ("string pulling").

A grid path only moves in 4 or 8 directions, so it zig-zags. A robot can drive
straight lines at any angle. Smoothing keeps a subset of the path's cells as
waypoints and replaces everything between them with straight segments, as long
as each segment has **line of sight**: it crosses no blocked cell.

Geometry: cell ``(r, c)`` is the unit square centred on ``(r, c)``, and segments
run between cell centres. A segment "crosses" every cell whose square it passes
through. If it passes exactly through a corner where four cells meet, both cells
beside the corner count as crossed (conservative), which matches the
no-corner-cutting rule of the grid planners.

Guarantee: every point of the smoothed path lies in a cell that is free in the
grid you pass in. To plan for a robot's size, smooth against the *inflated*
grid (see :mod:`gridplan.inflation`). Note that inflation checks clearance at
cell centres; a straight segment may pass up to ~0.71 cells (half a diagonal)
from a centre, so add that much to the inflation radius if you need strict
continuous clearance.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

from gridplan.grid import Cell, OccupancyGrid


def supercover_cells(a: Cell, b: Cell) -> list[Cell]:
    """Every cell the segment between the centres of ``a`` and ``b`` passes through.

    Walks the segment one cell boundary at a time (an integer-only variant of
    Amanatides & Woo's voxel traversal). Comparing which boundary comes next
    uses exact integer arithmetic, so there is no floating-point error. When the
    segment passes exactly through a corner, both side cells are included.

    Returns:
        Cells in order from ``a`` to ``b`` (side cells of a corner crossing come
        just before the diagonal cell).
    """
    (r, c), (r_end, c_end) = a, b
    d_row, d_col = abs(r_end - r), abs(c_end - c)
    step_r = 1 if r_end > r else -1
    step_c = 1 if c_end > c else -1
    rows_crossed = cols_crossed = 0
    cells = [(r, c)]
    while rows_crossed < d_row or cols_crossed < d_col:
        # The next row boundary is at fraction (2*rows_crossed + 1) / (2*d_row) of the
        # segment, the next column boundary at (2*cols_crossed + 1) / (2*d_col).
        # Cross-multiplying compares them without division.
        to_row = (2 * rows_crossed + 1) * d_col
        to_col = (2 * cols_crossed + 1) * d_row
        if to_row == to_col:  # exactly through a corner
            cells += [(r + step_r, c), (r, c + step_c)]
            r, c = r + step_r, c + step_c
            rows_crossed, cols_crossed = rows_crossed + 1, cols_crossed + 1
        elif to_row < to_col:
            r, rows_crossed = r + step_r, rows_crossed + 1
        else:
            c, cols_crossed = c + step_c, cols_crossed + 1
        # Invariant: never walk past the end. Guards against an infinite loop.
        assert rows_crossed <= d_row and cols_crossed <= d_col, "supercover overshot"
        cells.append((r, c))
    return cells


def line_of_sight(grid: OccupancyGrid, a: Cell, b: Cell) -> bool:
    """Whether a straight segment between the centres of ``a`` and ``b`` crosses only free cells.

    Raises:
        ValueError: If ``a`` or ``b`` is outside the grid.
    """
    if len(grid.shape) != 2:
        raise ValueError("line_of_sight supports 2D grids only")
    for cell in (a, b):
        if not grid.in_bounds(cell):
            raise ValueError(f"{cell} is outside the grid of shape {grid.shape}")
    # All crossed cells lie in the bounding box of a and b, so they are in bounds.
    return all(not grid.occupied[cell] for cell in supercover_cells(a, b))


def smooth_path(grid: OccupancyGrid, path: Sequence[Cell]) -> list[Cell]:
    """Shorten a grid path by replacing runs of cells with straight segments.

    Greedy shortcutting: from the current waypoint, keep extending a straight
    segment along the path while it still has line of sight; when it is
    blocked, the last visible cell becomes the next waypoint. Each step costs
    one line-of-sight check per path cell, so the whole pass is fast.

    The result is a subsequence of ``path`` with the same endpoints, and its
    length (:func:`gridplan.search.path_cost`) is never longer than the
    original's, by the triangle inequality.

    On a cost-aware grid (:meth:`OccupancyGrid.with_costs`), a shortcut is only
    taken if it costs no more than the stretch it replaces, measured with
    :func:`segment_cost` on both sides. So :func:`weighted_path_cost` never goes
    up, and smoothing does not pull a path back towards the obstacles the costs
    were steering it away from. It is not necessarily the shortest
    any-angle path; Theta* searches for that directly.

    Args:
        grid: The grid the path must stay clear of (use the inflated grid for a
            robot with a radius).
        path: A path from a planner, e.g. ``result.path``.

    Returns:
        Waypoints from start to goal; ``[]`` for an empty path.

    Raises:
        ValueError: If any cell of ``path`` is outside ``grid`` or on an
            obstacle, or if two consecutive waypoints have no line of sight on
            ``grid``. A path planned on another map (e.g. the plain map while
            smoothing against the inflated one) used to be returned unchanged,
            emitting segments straight through obstacles.
    """
    if len(grid.shape) != 2:
        raise ValueError("smooth_path supports 2D grids only")
    if not path:
        return []
    _check_path_on_grid(grid, path)
    if len(path) == 1:
        return [path[0]]
    # Cost of the original path up to each index, for the cost-aware acceptance test.
    prefix = [0.0, *itertools.accumulate(segment_cost(grid, a, b) for a, b in _pairs(path))]
    waypoints = [path[0]]
    anchor = 0
    while anchor < len(path) - 1:
        reach = anchor + 1  # the next cell of a path planned on this grid is a legal move
        while reach + 1 < len(path) and _shortcut_ok(grid, path, prefix, anchor, reach + 1):
            reach += 1
        if not line_of_sight(grid, path[anchor], path[reach]):
            raise ValueError(
                f"no line of sight from {path[anchor]} to {path[reach]} on this grid; "
                "smooth against the grid the path was planned on"
            )
        waypoints.append(path[reach])
        anchor = reach
    return waypoints


def _check_path_on_grid(grid: OccupancyGrid, path: Sequence[Cell]) -> None:
    """Raise unless every cell of ``path`` lies on ``grid`` and is free."""
    for cell in path:
        if not grid.in_bounds(cell):
            raise ValueError(f"path cell {cell} is outside the grid of shape {grid.shape}")
    blocked = [cell for cell in path if not grid.is_free(cell)]
    if blocked:
        raise ValueError(
            f"path crosses blocked cells on this grid: {blocked[:3]}; "
            "smooth against the grid the path was planned on"
        )


def _shortcut_ok(
    grid: OccupancyGrid, path: Sequence[Cell], prefix: list[float], i: int, j: int
) -> bool:
    """Whether path[i] -> path[j] may replace the stretch between them."""
    if not line_of_sight(grid, path[i], path[j]):
        return False
    if not grid.is_cost_aware:
        return True  # shorter by the triangle inequality
    return segment_cost(grid, path[i], path[j]) <= prefix[j] - prefix[i] + 1e-9


def segment_cost(grid: OccupancyGrid, a: Cell, b: Cell) -> float:
    """Cost of driving the straight segment ``a -> b``.

    On a plain grid this is its length. On a cost-aware grid it is
    ``length * (1 + cost_weight * mean cost of the cells it crosses)``, where
    "crosses" excludes the start cell, the same convention as grid moves
    (which pay for the cell they enter). For an orthogonal step this equals
    the grid move's cost; for longer segments it is an approximation of the
    integral of the cost along the line.

    Raises:
        ValueError: If ``a`` or ``b`` is outside the grid (a negative index
            would otherwise silently read the wrapped row).
    """
    for cell in (a, b):
        if not grid.in_bounds(cell):
            raise ValueError(f"{cell} is outside the grid of shape {grid.shape}")
    length = math.dist(a, b)
    if not grid.is_cost_aware or a == b:
        return length
    assert grid.costs is not None
    crossed = supercover_cells(a, b)[1:]
    mean = sum(float(grid.costs[cell]) for cell in crossed) / len(crossed)
    return length * (1.0 + grid.cost_weight * mean)


def weighted_path_cost(grid: OccupancyGrid, path: Sequence[Cell]) -> float:
    """Sum of :func:`segment_cost` along ``path``; the plain length on a plain grid."""
    return sum(segment_cost(grid, a, b) for a, b in _pairs(path))


def path_cells(path: Sequence[Cell]) -> list[Cell]:
    """Every cell a path passes through, including along straight segments, in order."""
    if not path:
        return []
    cells = [path[0]]
    for a, b in _pairs(path):
        cells.extend(supercover_cells(a, b)[1:])
    return cells


def _pairs(path: Sequence[Cell]):
    return itertools.pairwise(path)
