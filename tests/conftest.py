"""Shared test helpers.

``reference_costs`` is a deliberately simple Dijkstra written independently of
``gridplan.search``, so the heuristics can be checked against true shortest-path
costs without trusting the code under test.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable

import numpy as np
import pytest

from gridplan.grid import Cell, Connectivity, OccupancyGrid


def grid_from_rows(rows: list[str]) -> OccupancyGrid:
    """Build a grid from strings: ``#`` = obstacle, anything else = free."""
    return OccupancyGrid.from_array([[ch == "#" for ch in row] for row in rows])


def random_test_grid(seed: int, shape: tuple[int, int] = (15, 15), density: float = 0.25):
    """A reproducible random grid for property-style tests."""
    rng = np.random.default_rng(seed)
    return OccupancyGrid(rng.random(shape) < density)


def first_free_cell(grid: OccupancyGrid) -> Cell:
    """The first free cell in row-major order (random grids may block (0, 0))."""
    rows, cols = np.nonzero(~grid.occupied)
    return int(rows[0]), int(cols[0])


def reference_costs(
    grid: OccupancyGrid, source: Cell, connectivity: Connectivity
) -> dict[Cell, float]:
    """Exact shortest-path cost from ``source`` to every reachable free cell.

    Move costs are symmetric, so this also equals the cost *to* ``source``.
    """
    dist: dict[Cell, float] = {source: 0.0}
    heap: list[tuple[float, Cell]] = [(0.0, source)]
    while heap:
        d, cell = heapq.heappop(heap)
        if d > dist[cell]:
            continue
        for neighbor, step in grid.neighbors(cell, connectivity):
            new_d = d + step
            if new_d < dist.get(neighbor, float("inf")):
                dist[neighbor] = new_d
                heapq.heappush(heap, (new_d, neighbor))
    return dist


def assert_valid_path(
    grid: OccupancyGrid, path: list[Cell], start: Cell, goal: Cell, connectivity: Connectivity
) -> None:
    """A path must run start -> goal through free cells using only legal moves."""
    assert path[0] == start
    assert path[-1] == goal
    for a, b in zip(path, path[1:], strict=False):
        legal = {cell for cell, _ in grid.neighbors(a, connectivity)}
        assert b in legal, f"illegal move {a} -> {b}"


@pytest.fixture
def make_grid() -> Callable[[list[str]], OccupancyGrid]:
    return grid_from_rows
