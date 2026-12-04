import math

import numpy as np
import pytest

from conftest import assert_valid_path, grid_from_rows, random_test_grid, reference_costs
from gridplan.dstar_lite import DStarLite
from gridplan.grid import SQRT2, Connectivity, OccupancyGrid
from gridplan.heuristics import ADMISSIBLE, HEURISTICS
from gridplan.inflation import inflate, obstacle_distance, proximity_costs
from gridplan.maps import corner_endpoints
from gridplan.search import astar, dijkstra, path_cost
from gridplan.smoothing import (
    line_of_sight,
    path_cells,
    segment_cost,
    smooth_path,
    weighted_path_cost,
)
from gridplan.theta_star import theta_star

# --- the cost model ---------------------------------------------------------------


def test_with_costs_validation():
    grid = OccupancyGrid.empty(2, 3)
    with pytest.raises(ValueError, match="shape"):
        grid.with_costs(np.zeros((3, 3)))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        grid.with_costs(np.full((2, 3), 1.5))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        grid.with_costs(np.full((2, 3), np.nan))
    with pytest.raises(ValueError, match="cost_weight"):
        grid.with_costs(np.zeros((2, 3)), weight=-1)


def test_costs_are_a_read_only_copy():
    costs = np.zeros((2, 2))
    grid = OccupancyGrid.empty(2, 2).with_costs(costs, 1.0)
    costs[0, 0] = 1.0
    assert grid.costs[0, 0] == 0.0
    with pytest.raises(ValueError):
        grid.costs[0, 0] = 0.5


def test_step_cost_pays_for_the_cell_entered():
    costs = np.zeros((3, 3))
    costs[1, 2] = 0.5
    costs[2, 2] = 1.0
    grid = OccupancyGrid.empty(3, 3).with_costs(costs, weight=2.0)
    moves = dict(grid.neighbors((1, 1), Connectivity.EIGHT))
    assert moves[(1, 2)] == pytest.approx(1.0 * (1 + 2.0 * 0.5))
    assert moves[(2, 2)] == pytest.approx(SQRT2 * (1 + 2.0 * 1.0))
    assert moves[(0, 1)] == pytest.approx(1.0)


def test_zero_weight_is_plain_distance():
    grid = random_test_grid(1, shape=(15, 15), density=0.2)
    costed = grid.with_costs(np.ones(grid.shape), weight=0.0)
    assert not costed.is_cost_aware
    start, goal = corner_endpoints(grid)
    assert astar(costed, start, goal).path == astar(grid, start, goal).path


# --- optimality is preserved --------------------------------------------------------


def random_cost_grid(seed: int, weight: float) -> OccupancyGrid:
    grid = random_test_grid(seed, shape=(20, 20), density=0.2)
    costs = np.random.default_rng(1000 + seed).random(grid.shape)
    return grid.with_costs(costs, weight)


def cases():
    for connectivity in (Connectivity.FOUR, Connectivity.EIGHT):
        for name in sorted(ADMISSIBLE[connectivity]):
            yield pytest.param(name, connectivity, id=f"{name}-{connectivity.name}")


@pytest.mark.parametrize(("name", "connectivity"), list(cases()))
@pytest.mark.parametrize("seed", range(15))
def test_astar_still_optimal_with_costs(seed, name, connectivity):
    grid = random_cost_grid(seed, weight=2.0)
    start, goal = corner_endpoints(grid)
    a = astar(grid, start, goal, heuristic=HEURISTICS[name], connectivity=connectivity)
    d = dijkstra(grid, start, goal, connectivity=connectivity)
    truth = reference_costs(grid, start, connectivity).get(goal)
    assert a.success == (truth is not None)
    if a.success:
        assert a.cost == pytest.approx(d.cost) == pytest.approx(truth)
        assert_valid_path(grid, a.path, start, goal, connectivity)


@pytest.mark.parametrize(("name", "connectivity"), list(cases()))
def test_heuristics_stay_admissible_and_consistent_with_costs(name, connectivity):
    grid = random_cost_grid(3, weight=5.0)
    goal = corner_endpoints(grid)[0]
    h = HEURISTICS[name]
    for cell, cost in reference_costs(grid, goal, connectivity).items():
        assert h(cell, goal) <= cost + 1e-9
    for cell in map(tuple, np.argwhere(~grid.occupied)):
        for neighbor, step in grid.neighbors(cell, connectivity):
            assert h(cell, goal) <= step + h(neighbor, goal) + 1e-9


# --- distance and proximity costs ---------------------------------------------------


def naive_distance(grid: OccupancyGrid) -> np.ndarray:
    obstacles = np.argwhere(grid.occupied)
    out = np.full(grid.shape, np.inf)
    for r, c in np.ndindex(grid.shape):
        for o_r, o_c in obstacles:
            gap = math.hypot(max(abs(r - o_r) - 0.5, 0), max(abs(c - o_c) - 0.5, 0))
            out[r, c] = min(out[r, c], gap)
    return out * grid.resolution


@pytest.mark.parametrize("seed", range(5))
def test_obstacle_distance_matches_naive(seed):
    grid = random_test_grid(seed, shape=(12, 14), density=0.08)
    grid = OccupancyGrid(grid.occupied, resolution=0.2)
    fast = obstacle_distance(grid, max_distance=10.0)
    np.testing.assert_allclose(fast, naive_distance(grid))
    capped = obstacle_distance(grid, max_distance=0.3)
    expected = naive_distance(grid)
    expected[expected > 0.3] = np.inf
    np.testing.assert_allclose(capped, expected)


def test_proximity_costs_shape():
    grid = grid_from_rows(["..........", ".....#....", ".........."])
    costs = proximity_costs(grid, radius=3.0, decay=2.0)
    assert costs[1, 5] == 1.0  # the obstacle itself
    assert costs.min() >= 0 and costs.max() <= 1
    row = costs[1]
    assert all(row[i] >= row[i - 1] for i in range(1, 6))  # rises towards the obstacle
    assert row[0] == 0.0  # 4.5 cells away: beyond the 3-cell radius
    with pytest.raises(ValueError, match="radius"):
        proximity_costs(grid, radius=0)


def test_inflate_keeps_costs():
    grid = random_test_grid(2).with_costs(np.full((15, 15), 0.25), 3.0)
    inflated = inflate(grid, 1.0)
    assert inflated.cost_weight == 3.0
    np.testing.assert_array_equal(inflated.costs, grid.costs)


# --- the behaviour costs are for ------------------------------------------------------

CORRIDOR = grid_from_rows(
    [
        "##############################",
        "..............................",
        "..............................",
        "..............................",
        "..............................",
        "..............................",
        "##############################",
    ]
)


def test_costs_pull_the_path_to_the_corridor_centre():
    plain = astar(CORRIDOR, (1, 0), (1, 29))
    costed_grid = CORRIDOR.with_costs(proximity_costs(CORRIDOR, radius=3.0), weight=3.0)
    costed = astar(costed_grid, (1, 0), (1, 29))
    distance = obstacle_distance(CORRIDOR, 10.0)

    def clearance(path):
        return np.mean([distance[c] for c in path])

    assert [r for r, _ in plain.path] == [1] * len(plain.path)  # hugs the wall
    assert 3 in {r for r, _ in costed.path}  # moves to the middle row
    assert clearance(costed.path) > clearance(plain.path) + 1.0
    assert path_cost(costed.path) > path_cost(plain.path)  # the price: a longer route


def test_more_weight_never_reduces_clearance_on_the_corridor():
    distance = obstacle_distance(CORRIDOR, 10.0)
    costs = proximity_costs(CORRIDOR, radius=3.0)
    previous = -1.0
    for weight in (0.0, 0.5, 1.0, 3.0, 10.0):
        path = astar(CORRIDOR.with_costs(costs, weight), (1, 0), (1, 29)).path
        mean = float(np.mean([distance[c] for c in path]))
        assert mean >= previous - 1e-9
        previous = mean


# --- cost-aware smoothing ------------------------------------------------------------


def test_segment_cost_on_plain_and_costed_grids():
    grid = OccupancyGrid.empty(3, 5)
    assert segment_cost(grid, (0, 0), (0, 4)) == pytest.approx(4.0)
    costs = np.zeros((3, 5))
    costs[0, 2] = 1.0
    costed = grid.with_costs(costs, weight=2.0)
    # Crosses (0,1), (0,2), (0,3), (0,4): mean cost 0.25.
    assert segment_cost(costed, (0, 0), (0, 4)) == pytest.approx(4.0 * (1 + 2.0 * 0.25))
    # An orthogonal step costs exactly what the grid move costs.
    assert segment_cost(costed, (0, 1), (0, 2)) == pytest.approx(
        dict(costed.neighbors((0, 1)))[(0, 2)]
    )


@pytest.mark.parametrize("seed", range(20))
def test_smoothing_never_raises_weighted_cost(seed):
    grid = random_test_grid(seed, shape=(25, 25), density=0.15)
    grid = grid.with_costs(proximity_costs(grid, radius=3.0), weight=3.0)
    start, goal = corner_endpoints(grid)
    result = astar(grid, start, goal)
    if not result.success:
        return
    smoothed = smooth_path(grid, result.path)
    assert smoothed[0] == start and smoothed[-1] == goal
    assert weighted_path_cost(grid, smoothed) <= weighted_path_cost(grid, result.path) + 1e-9


def test_cost_aware_smoothing_keeps_clearance_that_plain_smoothing_loses():
    costed_grid = CORRIDOR.with_costs(proximity_costs(CORRIDOR, radius=3.0), weight=3.0)
    path = astar(costed_grid, (1, 0), (1, 29)).path
    distance = obstacle_distance(CORRIDOR, 10.0)

    def mean_clearance(points):  # start and goal touch the wall, so compare the mean
        return float(np.mean([distance[c] for c in path_cells(points)]))

    aware = smooth_path(costed_grid, path)
    blind = smooth_path(CORRIDOR, path)  # same path, smoothed as if costs did not exist
    assert blind == [(1, 0), (1, 29)]  # straight along the wall
    assert aware == [(1, 0), (3, 2), (3, 27), (1, 29)]  # out to the centre and back
    assert mean_clearance(aware) > mean_clearance(blind) + 1.5


# --- Theta* and D* Lite on cost-aware grids --------------------------------------------


@pytest.mark.parametrize("seed", range(15))
def test_theta_star_on_cost_grids(seed):
    grid = random_cost_grid(seed, weight=2.0)
    start, goal = corner_endpoints(grid)
    result = theta_star(grid, start, goal)
    assert result.success == dijkstra(grid, start, goal).success
    if not result.success:
        return
    assert result.cost == pytest.approx(weighted_path_cost(grid, result.path))
    for a, b in zip(result.path, result.path[1:], strict=False):
        assert line_of_sight(grid, a, b)
    assert result.cost >= path_cost(result.path) - 1e-9  # costs never make it cheaper


def test_theta_star_costs_pull_the_path_to_the_corridor_centre():
    costed = CORRIDOR.with_costs(proximity_costs(CORRIDOR, radius=3.0), weight=3.0)
    plain = theta_star(CORRIDOR, (1, 0), (1, 29))
    aware = theta_star(costed, (1, 0), (1, 29))
    assert plain.path == [(1, 0), (1, 29)]  # one straight segment along the wall
    assert max(r for r, _ in aware.path) >= 3  # out to the middle row
    assert weighted_path_cost(costed, aware.path) < weighted_path_cost(costed, plain.path)


@pytest.mark.parametrize("connectivity", [Connectivity.FOUR, Connectivity.EIGHT])
@pytest.mark.parametrize("seed", range(15))
def test_dstar_lite_on_cost_grids_matches_dijkstra(seed, connectivity):
    """Cost-aware moves are directed (entering a cell pays its cost); D* Lite must still
    equal a fresh optimal search, initially and after moves and map changes."""
    rng = np.random.default_rng(seed)
    grid = random_cost_grid(seed, weight=3.0)
    start, goal = corner_endpoints(grid)
    planner = DStarLite(grid, start, goal, connectivity=connectivity)
    occupied = grid.occupied.copy()
    result = planner.plan()
    for step in range(4):
        reference = dijkstra(grid.with_occupied(occupied), start, goal, connectivity=connectivity)
        assert result.status == reference.status, step
        if reference.success:
            assert result.cost == pytest.approx(reference.cost), step
            assert_valid_path(grid.with_occupied(occupied), result.path, start, goal, connectivity)
        if result.success and len(result.path) > 3:
            start = result.path[2]
            planner.move_start(start)
        cells = {tuple(int(v) for v in rng.integers(0, 20, size=2)) for _ in range(6)}
        changes = {c: bool(rng.random() < 0.6) for c in cells if c not in (start, goal)}
        for cell, value in changes.items():
            occupied[cell] = value
        planner.update_cells(changes)
        result = planner.plan()


def test_dstar_lite_keeps_costs_in_its_grid_snapshot():
    grid = random_cost_grid(1, weight=2.0)
    planner = DStarLite(grid, *corner_endpoints(grid))
    assert planner.grid.is_cost_aware
    np.testing.assert_array_equal(planner.grid.costs, grid.costs)
