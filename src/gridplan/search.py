"""Best-first graph search on occupancy grids: A*, Dijkstra and Greedy Best-First.

All three algorithms run the **same engine** (:func:`best_first_search`). They
differ only in the priority used to order the open set:

==================  ===================  ======================================
Algorithm           priority f(n)        guarantee
==================  ===================  ======================================
A*                  g(n) + w * h(n)      optimal if h is consistent and w = 1
Dijkstra            g(n)                 optimal; ignores the goal direction
Greedy Best-First   h(n)                 fast, but not optimal
==================  ===================  ======================================

``g(n)`` is the cheapest known cost from the start to ``n``, and ``h(n)`` is the
heuristic estimate from ``n`` to the goal.
"""

from __future__ import annotations

import heapq
import itertools
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, Protocol, cast

from gridplan.grid import CellT, Connectivity, Node, SearchSpace, resolve_connectivity
from gridplan.heuristics import Heuristic, default_heuristic, zero

PriorityFn = Callable[[float, float], float]
"""Maps ``(g, h)`` to the priority used to order the open set (lower = sooner)."""


class SearchStatus(Enum):
    """Outcome of a search."""

    SUCCESS = "success"
    NO_PATH = "no_path"
    START_INVALID = "start_invalid"
    GOAL_INVALID = "goal_invalid"


@dataclass(frozen=True)
class SearchTrace(Generic[CellT]):
    """Step-by-step record of a search, for visualization.

    Attributes:
        expanded: Cells in the order they were expanded (popped and closed).
        discovered: ``discovered[i]`` lists the cells pushed onto the open set
            while expanding ``expanded[i]``. The start cell, pushed before the
            first expansion, is not included.
    """

    expanded: list[CellT] = field(default_factory=list)
    discovered: list[list[CellT]] = field(default_factory=list)

    def open_set_after(self, step: int) -> set[CellT]:
        """Cells on the open set (discovered but not yet expanded) after ``step`` expansions."""
        seen: set[CellT] = set()
        for cells in self.discovered[:step]:
            seen.update(cells)
        if self.expanded:
            seen.add(self.expanded[0])  # the start, which was pushed before step 0
        return seen - set(self.expanded[:step])


@dataclass(frozen=True)
class SearchResult(Generic[CellT]):
    """What a planner returns.

    Attributes:
        status: Why the search ended.
        path: Cells from start to goal inclusive; empty unless ``status`` is SUCCESS.
        cost: Total path cost; ``math.inf`` when there is no path.
        nodes_expanded: Number of cells popped from the open set and closed.
        runtime_s: Wall-clock search time in seconds.
        trace: Expansion record, only present when requested with ``record_trace``.
    """

    status: SearchStatus
    path: list[CellT]
    cost: float
    nodes_expanded: int
    runtime_s: float
    trace: SearchTrace[CellT] | None = None

    @property
    def success(self) -> bool:
        """Whether a path was found."""
        return self.status is SearchStatus.SUCCESS


class Planner(Protocol):
    """The common interface of :func:`astar`, :func:`dijkstra` and :func:`greedy_best_first`."""

    def __call__(
        self,
        grid: SearchSpace[CellT],
        start: CellT,
        goal: CellT,
        *,
        connectivity: Connectivity | None = ...,
        record_trace: bool = ...,
    ) -> SearchResult[CellT]:
        """Plan a path from ``start`` to ``goal`` on ``grid``."""
        ...


# --- public planners ----------------------------------------------------------


def astar(
    grid: SearchSpace[CellT],
    start: CellT,
    goal: CellT,
    *,
    heuristic: Heuristic | None = None,
    connectivity: Connectivity | None = None,
    weight: float = 1.0,
    record_trace: bool = False,
) -> SearchResult[CellT]:
    """Plan with A*, using priority ``f = g + weight * h``.

    Args:
        grid: The map.
        start: Start cell ``(row, col)``.
        goal: Goal cell ``(row, col)``.
        heuristic: Estimate of the remaining cost. Defaults to the tightest
            admissible one for ``connectivity`` (Manhattan for 4, Octile for 8).
        connectivity: Allowed moves. Defaults to EIGHT on a 2D grid and
            TWENTY_SIX on a 3D :class:`gridplan.grid3d.VoxelGrid`.
        weight: Heuristic weight. ``1.0`` is classic, optimal A*. ``> 1`` is
            Weighted A*: faster, with cost at most ``weight`` times the optimum.
        record_trace: Record the expansion order for visualization.

    Returns:
        The search result.

    Raises:
        ValueError: If ``start`` or ``goal`` is out of bounds, or ``weight`` is
            negative or not finite (a NaN weight silently destroys the heap
            order and returns a non-optimal path).
    """
    if not (math.isfinite(weight) and weight >= 0):
        raise ValueError(f"weight must be finite and non-negative, got {weight}")
    connectivity = resolve_connectivity(grid, connectivity)
    h = heuristic if heuristic is not None else default_heuristic(connectivity)
    return best_first_search(
        grid,
        start,
        goal,
        heuristic=h,
        priority=lambda g, h_value: g + weight * h_value,
        connectivity=connectivity,
        record_trace=record_trace,
    )


def dijkstra(
    grid: SearchSpace[CellT],
    start: CellT,
    goal: CellT,
    *,
    connectivity: Connectivity | None = None,
    record_trace: bool = False,
) -> SearchResult[CellT]:
    """Plan with Dijkstra's algorithm (priority ``f = g``). Always optimal.

    See :func:`astar` for the arguments.
    """
    return best_first_search(
        grid,
        start,
        goal,
        heuristic=zero,
        priority=lambda g, _h: g,
        connectivity=connectivity,
        record_trace=record_trace,
    )


def greedy_best_first(
    grid: SearchSpace[CellT],
    start: CellT,
    goal: CellT,
    *,
    heuristic: Heuristic | None = None,
    connectivity: Connectivity | None = None,
    record_trace: bool = False,
) -> SearchResult[CellT]:
    """Plan with Greedy Best-First search (priority ``f = h``). Fast but not optimal.

    It ignores the cost already travelled and always heads for whatever looks
    closest to the goal, so it can be lured into long detours.

    See :func:`astar` for the arguments.
    """
    connectivity = resolve_connectivity(grid, connectivity)
    h = heuristic if heuristic is not None else default_heuristic(connectivity)
    return best_first_search(
        grid,
        start,
        goal,
        heuristic=h,
        priority=lambda _g, h_value: h_value,
        connectivity=connectivity,
        record_trace=record_trace,
    )


ALGORITHMS: tuple[str, ...] = ("astar", "dijkstra", "greedy", "theta")
"""Names accepted by :func:`plan`."""


def plan(
    algorithm: str,
    grid: SearchSpace[CellT],
    start: CellT,
    goal: CellT,
    *,
    heuristic: Heuristic | None = None,
    connectivity: Connectivity | None = None,
    weight: float = 1.0,
    record_trace: bool = False,
) -> SearchResult[CellT]:
    """Run a planner chosen by name: ``"astar"``, ``"dijkstra"``, ``"greedy"`` or ``"theta"``.

    Convenient for CLIs and benchmarks. ``heuristic`` is ignored by Dijkstra
    (it uses no heuristic), and ``weight`` only applies to A*.

    Raises:
        ValueError: If ``algorithm`` is unknown.
    """
    if algorithm == "astar":
        return astar(
            grid,
            start,
            goal,
            heuristic=heuristic,
            connectivity=connectivity,
            weight=weight,
            record_trace=record_trace,
        )
    if algorithm == "dijkstra":
        return dijkstra(grid, start, goal, connectivity=connectivity, record_trace=record_trace)
    if algorithm == "greedy":
        return greedy_best_first(
            grid,
            start,
            goal,
            heuristic=heuristic,
            connectivity=connectivity,
            record_trace=record_trace,
        )
    if algorithm == "theta":
        # Deferred imports: theta_star imports this module.
        from gridplan.grid import Cell, OccupancyGrid
        from gridplan.theta_star import theta_star

        if not isinstance(grid, OccupancyGrid):
            raise ValueError("Theta* supports 2D grids only (its line-of-sight check is 2D)")
        result = theta_star(
            grid,
            cast(Cell, start),
            cast(Cell, goal),
            heuristic=heuristic,
            connectivity=connectivity,
            record_trace=record_trace,
        )
        return cast("SearchResult[CellT]", result)
    raise ValueError(f"unknown algorithm {algorithm!r}; choose from {ALGORITHMS}")


# --- engine -------------------------------------------------------------------


def best_first_search(
    grid: SearchSpace[CellT],
    start: CellT,
    goal: CellT,
    *,
    heuristic: Heuristic,
    priority: PriorityFn,
    connectivity: Connectivity | None = None,
    record_trace: bool = False,
) -> SearchResult[CellT]:
    """Generic best-first search, the engine behind every planner in this module.

    Open-set entries are ``(f, h, counter, cell)`` tuples in a binary heap:

    * ``f`` orders the search.
    * ``h`` breaks ties on ``f`` in favour of the cell nearer the goal, which
      avoids expanding many equally good cells on open ground.
    * ``counter`` breaks remaining ties first-in-first-out, which keeps results
      deterministic and means tuples never fall through to comparing cells.

    ``f`` is rounded to ``_F_DECIMALS`` places before going on the heap. With
    sqrt(2) diagonals, ``g`` (a running sum) and ``h`` (a closed-form formula) pick
    up different floating-point error, so mathematically equal ``f`` values would
    differ in the last bit and the ``h`` tie-break would never fire. Only the heap
    key is rounded; ``g`` and the returned cost stay exact.

    ``heapq`` has no decrease-key, so we use **lazy deletion**: when a cheaper
    route to a cell is found we push a new entry and leave the old one in the
    heap; stale entries are skipped when popped because the cell is already
    closed. A closed cell is never reopened, which is correct for A* with a
    consistent heuristic and for Dijkstra.

    Args:
        grid: The map.
        start: Start cell.
        goal: Goal cell.
        heuristic: ``h(cell, goal)``.
        priority: ``f(g, h)``.
        connectivity: Allowed moves.
        record_trace: Record the expansion order for visualization.

    Returns:
        The search result.

    Raises:
        ValueError: If ``start`` or ``goal`` is out of bounds.
    """
    t_start = time.perf_counter()
    connectivity = resolve_connectivity(grid, connectivity)
    _check_in_bounds(grid, start, "start")
    _check_in_bounds(grid, goal, "goal")
    trace: SearchTrace[CellT] | None = SearchTrace() if record_trace else None
    if not grid.is_free(start):
        return _failure(SearchStatus.START_INVALID, 0, t_start, trace)
    if not grid.is_free(goal):
        return _failure(SearchStatus.GOAL_INVALID, 0, t_start, trace)

    counter = itertools.count()
    h_start = heuristic(start, goal)
    open_heap: list[tuple[float, float, int, CellT]] = [
        (_heap_key(priority(0.0, h_start)), h_start, next(counter), start)
    ]
    g_cost: dict[CellT, float] = {start: 0.0}
    came_from: dict[CellT, CellT] = {}
    closed: set[CellT] = set()

    while open_heap:
        cell = heapq.heappop(open_heap)[-1]
        if cell in closed:
            continue  # stale entry left behind by lazy deletion
        closed.add(cell)
        if trace is not None:
            trace.expanded.append(cell)
            trace.discovered.append([])

        if cell == goal:
            path = reconstruct_path(came_from, goal)
            return SearchResult(
                SearchStatus.SUCCESS, path, g_cost[goal], len(closed), _elapsed(t_start), trace
            )

        for neighbor, step_cost in grid.neighbors(cell, connectivity):
            if neighbor in closed:
                continue
            new_g = g_cost[cell] + step_cost
            if new_g < g_cost.get(neighbor, math.inf):
                g_cost[neighbor] = new_g
                came_from[neighbor] = cell
                h = heuristic(neighbor, goal)
                f = _heap_key(priority(new_g, h))
                heapq.heappush(open_heap, (f, h, next(counter), neighbor))
                if trace is not None:
                    trace.discovered[-1].append(neighbor)

    return _failure(SearchStatus.NO_PATH, len(closed), t_start, trace)


def reconstruct_path(came_from: dict[CellT, CellT], goal: CellT) -> list[CellT]:
    """Follow parent links back from ``goal`` and return the path start -> goal.

    Raises:
        ValueError: If ``came_from`` contains a cycle (it cannot come from the
            built-in planners, but it is a public helper).
    """
    path = [goal]
    while path[-1] in came_from:
        if len(path) > len(came_from):
            raise ValueError(f"came_from contains a cycle reaching {goal}")
        path.append(came_from[path[-1]])
    path.reverse()
    return path


def path_cost(path: Sequence[Node]) -> float:
    """Euclidean length of ``path`` (1 per straight step, sqrt(2) / sqrt(3) per diagonal).

    Works for 2D and 3D paths, and for any-angle paths with longer segments.
    """
    return sum(math.dist(a, b) for a, b in itertools.pairwise(path))


# --- helpers ------------------------------------------------------------------

_F_DECIMALS = 9
"""Precision of heap keys; far finer than any real step cost, coarser than float noise."""


def _heap_key(f: float) -> float:
    return round(f, _F_DECIMALS)


def _check_in_bounds(grid: SearchSpace[Any], cell: Any, name: str) -> None:
    if not grid.in_bounds(cell):
        raise ValueError(f"{name} {cell} is outside the grid of shape {grid.shape}")


def _elapsed(t_start: float) -> float:
    return time.perf_counter() - t_start


def _failure(
    status: SearchStatus,
    nodes_expanded: int,
    t_start: float,
    trace: SearchTrace | None = None,
) -> SearchResult[CellT]:
    return SearchResult(status, [], math.inf, nodes_expanded, _elapsed(t_start), trace)
