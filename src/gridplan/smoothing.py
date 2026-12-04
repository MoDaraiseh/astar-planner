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
grid (see :mod:`gridplan.inflation`). Plain inflation checks clearance at cell
centres, and a straight segment can pass up to ~0.71 cells (half a diagonal) from
a centre; inflate with ``along_segments=True`` to guarantee the clearance at
every point of the smoothed path.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

from gridplan.grid import CellT, Node


def supercover_cells(a: Node, b: Node) -> list[Node]:
    """Every cell the segment between the centres of ``a`` and ``b`` passes through.

    Works in 2D and 3D. Walks the segment one cell boundary at a time (an
    integer-only variant of Amanatides & Woo's voxel traversal): the next boundary
    on axis ``i`` is at fraction ``(2 * crossed_i + 1) / (2 * delta_i)`` of the
    segment, and fractions are compared by cross-multiplying, so there is no
    floating-point error.

    When the segment crosses several boundaries at once (a corner in 2D, an edge or
    corner in 3D), every cell touching that point along the way is included: the
    cells for each partial step, then the full step. In 2D that is the two side
    cells of a corner, which matches the no-corner-cutting rule.

    Returns:
        Cells in order from ``a`` to ``b`` (partial-step cells of a simultaneous
        crossing come just before the cell it leads into).
    """
    if len(a) == 2:
        return _supercover_2d(a, b)  # same cells, much faster: it runs in every LOS check
    dims = len(a)
    deltas = [abs(e - s) for s, e in zip(a, b, strict=True)]
    steps = [1 if e > s else -1 for s, e in zip(a, b, strict=True)]
    crossed = [0] * dims
    position = list(a)
    cells: list[Node] = [tuple(a)]
    while any(crossed[i] < deltas[i] for i in range(dims)):
        axes = _next_boundaries(crossed, deltas)
        for size in range(1, len(axes)):  # partial steps of a simultaneous crossing
            for subset in itertools.combinations(axes, size):
                cell = list(position)
                for i in subset:
                    cell[i] += steps[i]
                cells.append(tuple(cell))
        for i in axes:
            position[i] += steps[i]
            crossed[i] += 1
        # Invariant: never walk past the end. Guards against an infinite loop.
        assert all(c <= d for c, d in zip(crossed, deltas, strict=True)), "supercover overshot"
        cells.append(tuple(position))
    return cells


def _supercover_2d(a: Node, b: Node) -> list[Node]:
    """The 2D special case of :func:`supercover_cells` (same output, no allocations)."""
    (r, c), (r_end, c_end) = a, b
    d_row, d_col = abs(r_end - r), abs(c_end - c)
    step_r = 1 if r_end > r else -1
    step_c = 1 if c_end > c else -1
    rows_crossed = cols_crossed = 0
    cells: list[Node] = [(r, c)]
    while rows_crossed < d_row or cols_crossed < d_col:
        to_row = (2 * rows_crossed + 1) * d_col
        to_col = (2 * cols_crossed + 1) * d_row
        if to_row == to_col:  # exactly through a corner: both side cells, then the diagonal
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


def _next_boundaries(crossed: list[int], deltas: list[int]) -> list[int]:
    """Axes whose next cell boundary the segment reaches first (several on a tie)."""
    best: list[int] = []
    for i, (c, d) in enumerate(zip(crossed, deltas, strict=True)):
        if c >= d:
            continue  # no more boundaries on this axis
        if not best:
            best = [i]
            continue
        j = best[0]
        # Compare (2c+1)/(2d) with (2c_j+1)/(2d_j) without dividing.
        here, there = (2 * c + 1) * deltas[j], (2 * crossed[j] + 1) * d
        if here < there:
            best = [i]
        elif here == there:
            best.append(i)
    return best


def line_of_sight(grid: Any, a: Node, b: Node) -> bool:
    """Whether a straight segment between the centres of ``a`` and ``b`` crosses only free cells.

    Works on 2D (:class:`OccupancyGrid`) and 3D (``VoxelGrid``) grids.

    Raises:
        ValueError: If ``a`` or ``b`` is outside the grid.
    """
    for cell in (a, b):
        if not grid.in_bounds(cell):
            raise ValueError(f"{cell} is outside the grid of shape {grid.shape}")
    # All crossed cells lie in the bounding box of a and b, so they are in bounds.
    return all(not grid.occupied[cell] for cell in supercover_cells(a, b))


def smooth_path(grid: Any, path: Sequence[CellT]) -> list[CellT]:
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
    """
    if len(path) <= 2:
        return list(path)
    # Cost of the original path up to each index, for the cost-aware acceptance test.
    prefix = [0.0, *itertools.accumulate(segment_cost(grid, a, b) for a, b in _pairs(path))]
    waypoints = [path[0]]
    anchor = 0
    while anchor < len(path) - 1:
        reach = anchor + 1  # the next cell is always visible: it is a legal grid move
        while reach + 1 < len(path) and _shortcut_ok(grid, path, prefix, anchor, reach + 1):
            reach += 1
        waypoints.append(path[reach])
        anchor = reach
    return waypoints


def _shortcut_ok(grid: Any, path: Sequence[Node], prefix: list[float], i: int, j: int) -> bool:
    """Whether path[i] -> path[j] may replace the stretch between them."""
    if not line_of_sight(grid, path[i], path[j]):
        return False
    if not getattr(grid, "is_cost_aware", False):
        return True  # shorter by the triangle inequality
    return segment_cost(grid, path[i], path[j]) <= prefix[j] - prefix[i] + 1e-9


def segment_cost(grid: Any, a: Node, b: Node) -> float:
    """Cost of driving the straight segment ``a -> b``.

    On a plain grid this is its length. On a cost-aware grid it is
    ``length * (1 + cost_weight * mean cost of the cells it crosses)``, where
    "crosses" excludes the start cell, the same convention as grid moves
    (which pay for the cell they enter). For an orthogonal step this equals
    the grid move's cost; for longer segments it is an approximation of the
    integral of the cost along the line.
    """
    length = math.dist(a, b)
    if not getattr(grid, "is_cost_aware", False) or a == b:
        return length
    assert grid.costs is not None
    crossed = supercover_cells(a, b)[1:]
    mean = sum(float(grid.costs[cell]) for cell in crossed) / len(crossed)
    return length * (1.0 + float(grid.cost_weight) * mean)


def weighted_path_cost(grid: Any, path: Sequence[Node]) -> float:
    """Sum of :func:`segment_cost` along ``path``; the plain length on a plain grid."""
    return sum(segment_cost(grid, a, b) for a, b in _pairs(path))


def path_cells(path: Sequence[Node]) -> list[Node]:
    """Every cell a path passes through, including along straight segments, in order."""
    if not path:
        return []
    cells = [path[0]]
    for a, b in _pairs(path):
        cells.extend(supercover_cells(a, b)[1:])
    return cells


def _pairs(path: Sequence[Any]) -> Any:
    return itertools.pairwise(path)
