"""Property test: A* with an admissible heuristic is optimal.

On many seeded random maps, A*'s path cost must equal Dijkstra's, and both must
equal the cost from the independent reference Dijkstra in ``conftest``.
"""

import numpy as np
import pytest

from conftest import assert_valid_path, random_test_grid, reference_costs
from gridplan.grid import Connectivity, OccupancyGrid
from gridplan.heuristics import ADMISSIBLE, HEURISTICS
from gridplan.search import astar, dijkstra

SEEDS = range(50)
DENSITY = 0.2  # ~80% of maps solvable; the rest exercise the no-path branch


def far_apart_free_cells(grid: OccupancyGrid):
    """First and last free cells in row-major order: roughly opposite corners."""
    rows, cols = np.nonzero(~grid.occupied)
    return (int(rows[0]), int(cols[0])), (int(rows[-1]), int(cols[-1]))


def cases():
    for connectivity in (Connectivity.FOUR, Connectivity.EIGHT):
        for name in sorted(ADMISSIBLE[connectivity]):
            yield pytest.param(name, connectivity, id=f"{name}-{connectivity.name}")


@pytest.mark.parametrize(("name", "connectivity"), list(cases()))
@pytest.mark.parametrize("seed", SEEDS)
def test_astar_cost_equals_dijkstra_cost(seed, name, connectivity):
    grid = random_test_grid(seed, shape=(25, 25), density=DENSITY)
    start, goal = far_apart_free_cells(grid)

    a = astar(grid, start, goal, heuristic=HEURISTICS[name], connectivity=connectivity)
    d = dijkstra(grid, start, goal, connectivity=connectivity)
    truth = reference_costs(grid, start, connectivity).get(goal)

    assert a.status == d.status
    if truth is None:
        assert not a.success
        return
    assert a.cost == pytest.approx(d.cost)
    assert d.cost == pytest.approx(truth)
    assert a.nodes_expanded <= d.nodes_expanded
    assert_valid_path(grid, a.path, start, goal, connectivity)


def test_random_maps_are_mostly_solvable():
    # Guards the property test above against silently testing only "no path" cases.
    solvable = 0
    for seed in SEEDS:
        grid = random_test_grid(seed, shape=(25, 25), density=DENSITY)
        start, goal = far_apart_free_cells(grid)
        solvable += dijkstra(grid, start, goal).success
    assert solvable >= 0.6 * len(SEEDS)
