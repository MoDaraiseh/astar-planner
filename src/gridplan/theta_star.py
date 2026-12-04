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

Cost-aware grids (:meth:`gridplan.grid.OccupancyGrid.with_costs`) are supported: segments are
costed with :func:`gridplan.smoothing.segment_cost`, and ``result.cost`` equals
:func:`gridplan.smoothing.weighted_path_cost` of the path.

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

from gridplan._common import check_in_bounds, elapsed, heap_key
from gridplan.grid import CellT, Connectivity, SearchSpace, resolve_connectivity
from gridplan.heuristics import Heuristic, euclidean
from gridplan.search import (
    SearchResult,
    SearchStatus,
    SearchTrace,
    failure_result,
    reconstruct_path,
)
from gridplan.smoothing import line_of_sight, segment_cost


def theta_star(
    grid: SearchSpace[CellT],
    start: CellT,
    goal: CellT,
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

    Works on 2D grids and 3D ``VoxelGrid`` grids.

    Raises:
        ValueError: If ``start`` or ``goal`` is out of bounds.
    """
    connectivity = resolve_connectivity(grid, connectivity)
    t_start = time.perf_counter()
    check_in_bounds(grid, start, "start")
    check_in_bounds(grid, goal, "goal")
    if not grid.is_free(start):
        return failure_result(SearchStatus.START_INVALID, 0, t_start)
    if not grid.is_free(goal):
        return failure_result(SearchStatus.GOAL_INVALID, 0, t_start)

    h = heuristic if heuristic is not None else euclidean
    trace: SearchTrace[CellT] | None = SearchTrace() if record_trace else None
    counter = itertools.count()
    g_cost: dict[CellT, float] = {start: 0.0}
    parent: dict[CellT, CellT] = {}  # the start has no parent
    closed: set[CellT] = set()
    h_start = h(start, goal)
    open_heap = [(heap_key(h_start), h_start, next(counter), start)]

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
                SearchStatus.SUCCESS, path, g_cost[goal], len(closed), elapsed(t_start), trace
            )

        for neighbor, _ in grid.neighbors(cell, connectivity):
            if neighbor in closed:
                continue
            via, new_g = _best_connection(grid, cell, neighbor, parent, g_cost)
            if new_g < g_cost.get(neighbor, math.inf):
                g_cost[neighbor] = new_g
                parent[neighbor] = via
                h_value = h(neighbor, goal)
                f = heap_key(new_g + h_value)
                heapq.heappush(open_heap, (f, h_value, next(counter), neighbor))
                if trace is not None:
                    trace.discovered[-1].append(neighbor)

    return failure_result(SearchStatus.NO_PATH, len(closed), t_start, trace)


def _best_connection(
    grid: SearchSpace[CellT],
    cell: CellT,
    neighbor: CellT,
    parent: dict[CellT, CellT],
    g_cost: dict[CellT, float],
) -> tuple[CellT, float]:
    """Return ``(new_parent, new_g)`` for ``neighbor``: the cheaper of the two options.

    Path 1 goes through ``cell``; path 2 goes straight from ``cell``'s parent, if it
    can see ``neighbor``. On a plain grid path 2 is never longer (triangle
    inequality), so this is classic Theta*. On a cost-aware grid the straight line
    can cross expensive cells, so both are compared, using :func:`segment_cost`
    (the same measure cost-aware smoothing uses).
    """
    via_cell = g_cost[cell] + segment_cost(grid, cell, neighbor)
    grandparent = parent.get(cell)
    if grandparent is not None and line_of_sight(grid, grandparent, neighbor):
        via_grandparent = g_cost[grandparent] + segment_cost(grid, grandparent, neighbor)
        # Tolerance: on a plain grid the shortcut is never longer, but sqrt(2) rounding
        # can make it look one ulp longer; classic Theta* takes it regardless.
        if via_grandparent <= via_cell + 1e-9:
            return grandparent, via_grandparent
    return cell, via_cell
