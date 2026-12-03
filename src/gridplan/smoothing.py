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
    original's, by the triangle inequality. It is not necessarily the shortest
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
    waypoints = [path[0]]
    anchor = 0
    while anchor < len(path) - 1:
        reach = anchor + 1  # the next cell is always visible: it is a legal grid move
        while reach + 1 < len(path) and line_of_sight(grid, path[anchor], path[reach + 1]):
            reach += 1
        waypoints.append(path[reach])
        anchor = reach
    return waypoints
