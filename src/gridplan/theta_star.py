"""Theta*: any-angle path planning (Nash, Daniel, Koenig & Felner, 2007).

A* on a grid can only produce paths made of 4 or 8 directions. Smoothing them
afterwards (:mod:`gridplan.smoothing`) helps, but it can only shortcut the path
A* already chose. Theta* builds the shortcut into the search itself:

When expanding ``cell`` and relaxing a ``neighbor``, it tries two options:

1. **Path 2 (any-angle):** if ``parent(cell)`` has line of sight to ``neighbor``,
   connect them with a straight segment, skipping ``cell`` entirely:
   ``g = g(parent) + dist(parent, neighbor)``.
2. **Path 1 (grid move):** otherwise, the usual A* step through ``cell``.

So parents are no longer adjacent cells; the path is a list of waypoints joined
by straight segments, and its cost is their total Euclidean length.

Heuristic: use **Euclidean** (the default). Octile is admissible for grid moves
but can *overestimate* an any-angle path (a straight line at a shallow angle is
shorter than the octile route), so it is not admissible here.

Theta* paths are usually close to, but not guaranteed to be, the true shortest
any-angle path.
"""

from __future__ import annotations

import heapq
import itertools
import math
import time

from gridplan.grid import Cell, Connectivity, OccupancyGrid, resolve_connectivity
from gridplan.heuristics import Heuristic, euclidean
from gridplan.search import (
    SearchResult,
    SearchStatus,
    SearchTrace,
    _check_in_bounds,
    _elapsed,
    _failure,
    _heap_key,
    reconstruct_path,
)
from gridplan.smoothing import line_of_sight


def theta_star(
    grid: OccupancyGrid,
    start: Cell,
    goal: Cell,
    *,
    heuristic: Heuristic | None = None,
    connectivity: Connectivity | None = None,
    record_trace: bool = False,
) -> SearchResult:
    """Plan an any-angle path with Theta*.

    Same interface as :func:`gridplan.search.astar`. ``result.path`` holds the
    waypoints (consecutive waypoints have line of sight), and ``result.cost`` is
    the Euclidean length of the path.

    Args:
        grid: The map.
        start: Start cell ``(row, col)``.
        goal: Goal cell ``(row, col)``.
        heuristic: Defaults to Euclidean, which is admissible for any-angle paths.
        connectivity: Which cells are expanded as neighbors (default EIGHT).
            The segments themselves can be at any angle either way.
        record_trace: Record the expansion order for visualization.

    Raises:
        ValueError: If ``start`` or ``goal`` is out of bounds, or the grid is not 2D.
    """
    if len(grid.shape) != 2:
        raise ValueError("Theta* supports 2D grids only (its line-of-sight check is 2D)")
    if getattr(grid, "is_cost_aware", False):
        raise ValueError(
            "Theta* does not support cost-aware grids yet: its straight segments are "
            "costed by length only. Use A* (+ smooth_path, which is cost-aware)."
        )
    connectivity = resolve_connectivity(grid, connectivity)
    t_start = time.perf_counter()
    _check_in_bounds(grid, start, "start")
    _check_in_bounds(grid, goal, "goal")
    trace: SearchTrace[Cell] | None = SearchTrace() if record_trace else None
    if not grid.is_free(start):
        return _failure(SearchStatus.START_INVALID, 0, t_start, trace)
    if not grid.is_free(goal):
        return _failure(SearchStatus.GOAL_INVALID, 0, t_start, trace)

    h = heuristic if heuristic is not None else euclidean
    counter = itertools.count()
    g_cost: dict[Cell, float] = {start: 0.0}
    parent: dict[Cell, Cell] = {}  # the start has no parent
    closed: set[Cell] = set()
    h_start = h(start, goal)
    open_heap = [(_heap_key(h_start), h_start, next(counter), start)]

    while open_heap:
        cell = heapq.heappop(open_heap)[-1]
        if cell in closed:
            continue
        closed.add(cell)
        if trace is not None:
            trace.expanded.append(cell)
            trace.discovered.append([])
        if cell == goal:
            path = reconstruct_path(parent, goal)
            return SearchResult(
                SearchStatus.SUCCESS, path, g_cost[goal], len(closed), _elapsed(t_start), trace
            )

        for neighbor, _ in grid.neighbors(cell, connectivity):
            if neighbor in closed:
                continue
            via, new_g = _best_connection(grid, cell, neighbor, parent, g_cost)
            if new_g < g_cost.get(neighbor, math.inf):
                g_cost[neighbor] = new_g
                parent[neighbor] = via
                h_value = h(neighbor, goal)
                f = _heap_key(new_g + h_value)
                heapq.heappush(open_heap, (f, h_value, next(counter), neighbor))
                if trace is not None:
                    trace.discovered[-1].append(neighbor)

    return _failure(SearchStatus.NO_PATH, len(closed), t_start, trace)


def _best_connection(
    grid: OccupancyGrid,
    cell: Cell,
    neighbor: Cell,
    parent: dict[Cell, Cell],
    g_cost: dict[Cell, float],
) -> tuple[Cell, float]:
    """Return ``(new_parent, new_g)`` for ``neighbor``: straight from grandparent if visible."""
    grandparent = parent.get(cell)
    if grandparent is not None and line_of_sight(grid, grandparent, neighbor):
        return grandparent, g_cost[grandparent] + _distance(grandparent, neighbor)
    return cell, g_cost[cell] + _distance(cell, neighbor)


def _distance(a: Cell, b: Cell) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])
