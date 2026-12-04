"""D* Lite: incremental replanning when the map changes (Koenig & Likhachev, 2002).

A robot often starts with an incomplete map and discovers obstacles as it
drives. Re-running A* from scratch after every discovery repeats almost all of
the previous work. D* Lite keeps its search state and repairs only the part of
it the new information affects.

Key ideas:

* **Backward search.** D* Lite searches from the *goal* towards the robot. The
  goal never moves, so as the robot drives, the search tree stays valid; only
  the heuristic's reference point (the robot) moves.
* **Two estimates per cell.** ``g(s)`` is the current cost-to-goal estimate;
  ``rhs(s)`` is a one-step lookahead, ``min over successors s' of c(s, s') + g(s')``.
  A cell is *consistent* when they agree. A map change makes some cells
  inconsistent; only those go on the priority queue and get repaired.
* **Key modifier ``km``.** When the robot moves, every queued key would need a
  new heuristic value. Instead, ``km`` accumulates how far the robot has moved and
  is added to new keys, which keeps old and new keys comparable without
  re-sorting the queue.

This follows the paper's optimized version: when a cell's cost drops, its
neighbours' ``rhs`` values are updated in O(1); a full recompute over all
successors only happens for cells whose ``rhs`` depended on a cell that got more
expensive. A lazy-deletion heap stands in for a decrease-key queue.
"""

from __future__ import annotations

import heapq
import itertools
import math
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np

from gridplan._common import heap_key
from gridplan.grid import (
    SQRT2,
    Cell,
    Connectivity,
    Node,
    OccupancyGrid,
    adjacent_cells,
    free_neighbors,
    resolve_connectivity,
)
from gridplan.grid3d import VoxelGrid, adjacent_voxels, voxel_free_neighbors
from gridplan.heuristics import Heuristic, default_heuristic
from gridplan.search import SearchResult, SearchStatus, astar

Key = tuple[float, float]
INF = math.inf


class DStarLite:
    """An incremental planner that keeps its search state between map updates.

    Typical loop::

        planner = DStarLite(known_map, start, goal)
        result = planner.plan()
        # robot moves one step along result.path ...
        planner.move_start(result.path[1])
        planner.update_cells({(4, 7): True})  # newly seen obstacle
        result = planner.plan()  # repairs only what changed
    """

    def __init__(
        self,
        grid: OccupancyGrid | VoxelGrid,
        start: Node,
        goal: Node,
        *,
        connectivity: Connectivity | None = None,
        heuristic: Heuristic | None = None,
    ) -> None:
        """Set up the planner on the robot's current knowledge of the map.

        Args:
            grid: The known map; copied, later changes go through :meth:`update_cells`.
            start: The robot's cell.
            goal: The goal cell.
            connectivity: Allowed moves.
            heuristic: Must be consistent; defaults to the tightest admissible one.

        Raises:
            ValueError: If ``start`` or ``goal`` is out of bounds.
        """
        if len(grid.shape) not in (2, 3):
            raise ValueError(f"D* Lite supports 2D and 3D grids, got shape {grid.shape}")
        for name, cell in (("start", start), ("goal", goal)):
            if not grid.in_bounds(cast(Any, cell)):
                raise ValueError(f"{name} {cell} is outside the grid of shape {grid.shape}")
        self._occupied = np.array(grid.occupied, dtype=bool)  # our own mutable copy
        self._resolution: float = grid.resolution
        self._origin: Any = grid.origin  # (x, y) in 2D, (x, y, z) in 3D
        # Traversal costs (see OccupancyGrid.with_costs). Entering cell n costs
        # step * (1 + weight * costs[n]): moves are *directed*, which D* Lite handles
        # as long as every cost is charged to the cell being entered, as here.
        self._costs = getattr(grid, "costs", None) if grid.is_cost_aware else None
        self._cost_weight = getattr(grid, "cost_weight", 0.0) if grid.is_cost_aware else 0.0
        connectivity = resolve_connectivity(grid, connectivity)
        self._connectivity = connectivity
        if len(grid.shape) == 2:  # the 2D move rule, shared with OccupancyGrid
            self._free_moves: Any = free_neighbors
            self._adjacent: Any = adjacent_cells
            self._all_moves = Connectivity.EIGHT
        else:  # the 3D move rule, shared with VoxelGrid
            self._free_moves = voxel_free_neighbors
            self._adjacent = adjacent_voxels
            self._all_moves = Connectivity.TWENTY_SIX
        self._h = heuristic if heuristic is not None else default_heuristic(connectivity)
        self.start, self.goal = start, goal
        self._km = 0.0
        self._g: dict[Node, float] = {}
        self._rhs: dict[Node, float] = {goal: 0.0}
        self._open: dict[Node, Key] = {}  # cell -> its current key (heap may hold stale ones)
        self._heap: list[tuple[Key, int, Node]] = []
        self._counter = itertools.count()
        self._push(goal)

    # --- public API ----------------------------------------------------------

    @property
    def grid(self) -> Any:
        """A snapshot of the planner's current map (an OccupancyGrid, or a VoxelGrid in 3D)."""
        if self._occupied.ndim == 3:
            return VoxelGrid(self._occupied, resolution=self._resolution, origin=self._origin)
        return OccupancyGrid(
            self._occupied,
            resolution=self._resolution,
            origin=self._origin,
            costs=self._costs,
            cost_weight=self._cost_weight,
        )

    def plan(self) -> SearchResult:
        """Repair the search as needed and return the path from the current start.

        ``nodes_expanded`` counts only the work done by *this* call, which is
        what makes the saving over re-running A* visible.
        """
        t_start = time.perf_counter()
        if self._occupied[self.start]:
            return _result(SearchStatus.START_INVALID, [], INF, 0, t_start)
        if self._occupied[self.goal]:
            return _result(SearchStatus.GOAL_INVALID, [], INF, 0, t_start)
        expanded = self._compute_shortest_path()
        cost = self._g_of(self.start)
        if cost == INF:
            return _result(SearchStatus.NO_PATH, [], INF, expanded, t_start)
        return _result(SearchStatus.SUCCESS, self._extract_path(), cost, expanded, t_start)

    def move_start(self, new_start: Node) -> None:
        """Tell the planner the robot has moved to ``new_start``."""
        if not all(0 <= c < n for c, n in zip(new_start, self._occupied.shape, strict=True)):
            raise ValueError(f"start {new_start} is outside the grid")
        self._km += self._h(self.start, new_start)
        self.start = new_start

    def update_cells(self, changes: Mapping[Node, bool]) -> None:
        """Apply map changes (``cell -> occupied``) and mark affected cells inconsistent.

        Changing one cell can change the cost of moves *into* it, *out of* it, and
        of diagonal moves *past* it (corner-cutting). All of those moves start
        at the cell itself or one of its neighbours, so those are the cells whose
        ``rhs`` is recomputed.
        """
        affected: set[Node] = set()
        for cell, occupied in changes.items():
            if self._occupied[cell] == occupied:
                continue
            self._occupied[cell] = occupied
            affected.add(cell)
            affected.update(self._adjacent(self._occupied.shape, cell, self._all_moves))
        for cell in affected:
            self._update_vertex(cell)

    # --- core algorithm ------------------------------------------------------

    def _compute_shortest_path(self) -> int:
        """Process inconsistent cells until the start's cost is settled.

        Returns the number of expansions (cells whose ``g`` was updated). Pops that
        only requeue a cell with a fresher key are not counted: no work is done
        on the cell.
        """
        expanded = 0
        while self._top_key() < self._key(self.start) or self._rhs_of(self.start) != self._g_of(
            self.start
        ):
            k_old, cell = self._pop()
            k_new = self._key(cell)
            if k_old < k_new:  # key is outdated (the robot moved): requeue with the new key
                self._push(cell)
                continue
            expanded += 1
            if self._g_of(cell) > self._rhs_of(cell):
                self._lower(cell)
            else:
                self._raise(cell)
        return expanded

    def _lower(self, cell: Node) -> None:
        """Overconsistent cell: its cost went down. Settle it and offer it to neighbours.

        A neighbour can only get cheaper *through this cell*, so its rhs is
        updated in O(1) instead of being recomputed from all its successors.
        """
        g = self._g[cell] = self._rhs[cell]
        for pred in self._predecessors(cell):
            if pred != self.goal:
                via = self._move_cost(pred, cell) + g
                if via < self._rhs_of(pred):
                    self._rhs[pred] = via
            self._requeue(pred)

    def _raise(self, cell: Node) -> None:
        """Underconsistent cell: its cost went up. Invalidate it and repair dependants.

        Only cells whose rhs came *through this cell* can be affected, so only
        those recompute rhs from scratch. "Came through" is an equality test on
        floats; the tolerance errs towards recomputing, which is always safe.
        """
        g_old = self._g_of(cell)
        self._g[cell] = INF
        for pred in [*self._predecessors(cell), cell]:
            through_cell = pred == cell or math.isclose(
                self._rhs_of(pred), self._move_cost(pred, cell) + g_old, abs_tol=1e-9
            )
            if through_cell and pred != self.goal:
                self._rhs[pred] = self._best_rhs(pred)
            self._requeue(pred)

    def _update_vertex(self, cell: Node) -> None:
        """Recompute rhs from scratch and fix the cell's place in the queue."""
        if cell != self.goal:
            self._rhs[cell] = self._best_rhs(cell)
        self._requeue(cell)

    def _best_rhs(self, cell: Node) -> float:
        return min((step + self._g_of(nbr) for nbr, step in self._successors(cell)), default=INF)

    def _requeue(self, cell: Node) -> None:
        """Queue the cell if it is inconsistent, with an up-to-date key; else dequeue it."""
        self._open.pop(cell, None)
        if self._g_of(cell) != self._rhs_of(cell):
            self._push(cell)

    def _move_cost(self, a: Node, b: Node) -> float:
        """Cost of the single move a -> b on the current map (INF if illegal).

        A move along several axes needs every partial step to be free (in 2D: both
        cells beside a diagonal), the same corner rule as the grids.
        """
        if self._occupied[a] or self._occupied[b]:
            return INF
        if len(a) == 2:  # the common case, without the general loop below
            d_row, d_col = b[0] - a[0], b[1] - a[1]
            if not (d_row and d_col):
                return self._entering(b, 1.0)
            if self._connectivity is Connectivity.FOUR:
                return INF
            if self._occupied[a[0] + d_row, a[1]] or self._occupied[a[0], a[1] + d_col]:
                return INF
            return self._entering(b, SQRT2)
        delta = [y - x for x, y in zip(a, b, strict=True)]
        axes = [i for i, d in enumerate(delta) if d]
        if len(axes) > self._connectivity.max_axes:
            return INF
        for size in range(1, len(axes)):
            for subset in itertools.combinations(axes, size):
                partial = tuple(x + delta[i] if i in subset else x for i, x in enumerate(a))
                if self._occupied[partial]:
                    return INF
        return self._entering(b, math.sqrt(len(axes)))

    def _entering(self, cell: Node, step: float) -> float:
        """Cost of a move of length ``step`` that enters ``cell``."""
        if self._costs is None:
            return step
        return step * (1.0 + self._cost_weight * float(self._costs[cell]))

    def _key(self, cell: Node) -> Key:
        """Priority ``(min(g, rhs) + h(start, cell) + km, min(g, rhs))``, rounded.

        Rounding matters for correctness, not just speed. With exact arithmetic,
        every cell on the cheapest route from the start gets a key strictly below
        the start's (equal first part, smaller second part), so the search settles
        the whole route before stopping. With sqrt(2) costs the first parts are
        summed in different orders and can differ by one ulp; a route cell could
        then sort *after* the start and be left unsettled, breaking path extraction.
        """
        best = min(self._g_of(cell), self._rhs_of(cell))
        return (heap_key(best + self._h(self.start, cell) + self._km), heap_key(best))

    def _successors(self, cell: Node) -> Iterator[tuple[Node, float]]:
        if self._occupied[cell]:
            return iter(())  # an obstacle has no way out
        moves: Iterator[tuple[Node, float]] = self._free_moves(
            self._occupied, cell, self._connectivity
        )
        if self._costs is None:
            return moves
        return ((nbr, self._entering(nbr, step)) for nbr, step in moves)

    def _predecessors(self, cell: Node) -> Iterator[Node]:
        # Moves are symmetric, so any cell that could move into `cell` is adjacent
        # to it. Including blocked ones is harmless: their rhs is simply INF.
        return self._adjacent(self._occupied.shape, cell, self._connectivity)  # type: ignore[no-any-return]

    def _extract_path(self) -> list[Node]:
        """Follow the cheapest successor from the start until the goal."""
        path = [self.start]
        cell = self.start
        limit = self._occupied.size
        while cell != self.goal:
            cell = min(
                self._successors(cell),
                # Ties go to the cell nearer the goal: with unknown cells assumed free,
                # many routes cost the same, and this keeps the robot heading goalwards.
                key=lambda move: (move[1] + self._g_of(move[0]), self._h(move[0], self.goal)),
            )[0]
            path.append(cell)
            if len(path) > limit:  # cannot happen with consistent g; guard anyway
                raise RuntimeError("D* Lite path extraction did not reach the goal")
        return path

    # --- bookkeeping ---------------------------------------------------------

    def _g_of(self, cell: Node) -> float:
        return self._g.get(cell, INF)

    def _rhs_of(self, cell: Node) -> float:
        return self._rhs.get(cell, INF)

    def _push(self, cell: Node) -> None:
        key = self._key(cell)
        self._open[cell] = key
        heapq.heappush(self._heap, (key, next(self._counter), cell))

    def _drop_stale(self) -> None:
        while self._heap:
            key, _, cell = self._heap[0]
            if self._open.get(cell) == key:
                return
            heapq.heappop(self._heap)

    def _top_key(self) -> Key:
        self._drop_stale()
        return self._heap[0][0] if self._heap else (INF, INF)

    def _pop(self) -> tuple[Key, Node]:
        self._drop_stale()
        key, _, cell = heapq.heappop(self._heap)
        del self._open[cell]
        return key, cell


def _result(
    status: SearchStatus, path: list[Node], cost: float, expanded: int, t_start: float
) -> SearchResult:
    return SearchResult(status, path, cost, expanded, time.perf_counter() - t_start)


# --- navigation simulation ----------------------------------------------------


@dataclass
class NavigationResult:
    """What happened when a robot drove through a partially known map.

    Attributes:
        reached_goal: Whether the robot arrived.
        trajectory: Cells the robot actually visited, start to final position.
        distance: Length of the trajectory.
        replans: Planner calls made after new obstacles were seen.
        total_expanded: Nodes expanded over the whole run (the planning effort).
        known: The robot's map at the end.
    """

    reached_goal: bool
    trajectory: list[Cell] = field(default_factory=list)
    distance: float = 0.0
    replans: int = 0
    total_expanded: int = 0
    known: OccupancyGrid | None = None


def navigate(
    true_grid: OccupancyGrid,
    start: Cell,
    goal: Cell,
    *,
    sensor_range: float = 3.0,
    planner: str = "dstar",
    connectivity: Connectivity = Connectivity.EIGHT,
    known: OccupancyGrid | None = None,
) -> NavigationResult:
    """Simulate a robot driving to ``goal`` while discovering obstacles.

    The robot starts with ``known`` (default: an empty map, the "free-space
    assumption"), senses every cell within ``sensor_range`` cells (Euclidean)
    of itself (new obstacles, and believed obstacles that are actually gone),
    replans when it sees something new, and takes one step along
    its current path.

    Args:
        true_grid: The real map, which the robot only sees through its sensor.
        start: Start cell.
        goal: Goal cell.
        sensor_range: Sensing radius in cells.
        planner: ``"dstar"`` (incremental D* Lite) or ``"astar"`` (A* from
            scratch after every discovery), for comparing planning effort.
        connectivity: Allowed moves.
        known: Initial map knowledge; must have the same shape as ``true_grid``.
    """
    if len(true_grid.shape) != 2:
        raise ValueError("navigate() simulates a 2D robot; use DStarLite directly in 3D")
    if planner not in ("dstar", "astar"):
        raise ValueError(f"planner must be 'dstar' or 'astar', got {planner!r}")
    known_arr = np.zeros(true_grid.shape, dtype=bool) if known is None else known.occupied.copy()

    def knowledge(occupied: np.ndarray) -> OccupancyGrid:
        """The robot's map: its obstacles, the true grid's metadata and costs.

        Traversal costs, if any, are taken as known in advance; only obstacles are sensed.
        """
        return true_grid.with_occupied(occupied)

    dstar = None
    if planner == "dstar":
        dstar = DStarLite(knowledge(known_arr), start, goal, connectivity=connectivity)
    nav = NavigationResult(reached_goal=False, trajectory=[start])
    position, path, need_plan = start, [], True
    for _ in range(4 * true_grid.occupied.size):  # generous cap on steps
        changes = _sense(true_grid, known_arr, position, sensor_range)
        if changes or need_plan:
            for cell, occupied in changes.items():
                known_arr[cell] = occupied
            result = _replan(dstar, changes, knowledge(known_arr), position, goal, connectivity)
            nav.total_expanded += result.nodes_expanded
            nav.replans += 0 if need_plan else 1
            need_plan = False
            if not result.success:
                break
            path = result.path
        if position == goal:
            nav.reached_goal = True
            break
        nxt = path[path.index(position) + 1]
        nav.distance += math.hypot(nxt[0] - position[0], nxt[1] - position[1])
        position = nxt
        nav.trajectory.append(position)
        if dstar is not None:
            dstar.move_start(position)
    nav.known = OccupancyGrid(known_arr)
    return nav


def _sense(
    true_grid: OccupancyGrid, known: np.ndarray, position: Cell, sensor_range: float
) -> dict[Cell, bool]:
    """Cells within range whose true state differs from what the robot believed.

    Both directions: newly seen obstacles (``True``) and believed obstacles that
    turn out to be free (``False``), e.g. a door that has been opened.
    """
    rows, cols = true_grid.shape
    reach = int(math.floor(sensor_range))
    r0, c0 = position
    changes: dict[Cell, bool] = {}
    for r in range(max(0, r0 - reach), min(rows, r0 + reach + 1)):
        for c in range(max(0, c0 - reach), min(cols, c0 + reach + 1)):
            in_range = math.hypot(r - r0, c - c0) <= sensor_range
            if in_range and bool(true_grid.occupied[r, c]) != bool(known[r, c]):
                changes[(r, c)] = bool(true_grid.occupied[r, c])
    return changes


def _replan(
    dstar: DStarLite | None,
    changes: dict[Cell, bool],
    known: OccupancyGrid,
    position: Cell,
    goal: Cell,
    connectivity: Connectivity,
) -> SearchResult[Cell]:
    if dstar is not None:
        dstar.update_cells(cast(Mapping[Node, bool], changes))
        return cast("SearchResult[Cell]", dstar.plan())
    return astar(known, position, goal, connectivity=connectivity)
