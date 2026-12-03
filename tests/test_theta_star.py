import math

import pytest

from conftest import grid_from_rows, random_test_grid
from gridplan.grid import Connectivity, OccupancyGrid
from gridplan.heuristics import euclidean, octile
from gridplan.maps import corner_endpoints
from gridplan.search import SearchStatus, astar, dijkstra, path_cost, plan
from gridplan.smoothing import line_of_sight
from gridplan.theta_star import theta_star

# --- required edge cases --------------------------------------------------------


def test_open_ground_is_one_straight_segment():
    grid = OccupancyGrid.empty(20, 20)
    result = theta_star(grid, (0, 0), (19, 7))
    assert result.path == [(0, 0), (19, 7)]
    assert result.cost == pytest.approx(math.hypot(19, 7))


def test_start_equals_goal():
    result = theta_star(OccupancyGrid.empty(3, 3), (1, 1), (1, 1))
    assert result.path == [(1, 1)]
    assert result.cost == 0.0


def test_no_path(make_grid):
    result = theta_star(make_grid(["..#..", "..#.."]), (0, 0), (0, 4))
    assert result.status is SearchStatus.NO_PATH
    assert result.path == []


def test_invalid_endpoints(make_grid):
    grid = make_grid(["#..", "..#"])
    assert theta_star(grid, (0, 0), (0, 2)).status is SearchStatus.START_INVALID
    assert theta_star(grid, (0, 1), (1, 2)).status is SearchStatus.GOAL_INVALID
    with pytest.raises(ValueError, match="outside"):
        theta_star(grid, (0, 1), (9, 9))


def test_bends_around_obstacle_with_few_waypoints():
    grid = grid_from_rows(
        [
            "..........",
            "..........",
            "...####...",
            "...####...",
            "..........",
        ]
    )
    result = theta_star(grid, (3, 0), (3, 9))
    assert 2 < len(result.path) <= 4
    assert result.cost < astar(grid, (3, 0), (3, 9)).cost


# --- heuristic ------------------------------------------------------------------


def test_octile_can_overestimate_any_angle_paths():
    # Why Theta* defaults to Euclidean: a straight line at a shallow angle is
    # shorter than the octile (grid) distance.
    assert octile((0, 0), (1, 3)) > math.hypot(1, 3)
    assert euclidean((0, 0), (1, 3)) == pytest.approx(math.hypot(1, 3))


# --- properties on random maps --------------------------------------------------


@pytest.mark.parametrize("connectivity", [Connectivity.FOUR, Connectivity.EIGHT])
@pytest.mark.parametrize("seed", range(40))
def test_theta_star_properties(seed, connectivity):
    grid = random_test_grid(seed, shape=(25, 25), density=0.2)
    start, goal = corner_endpoints(grid)
    theta = theta_star(grid, start, goal, connectivity=connectivity)
    grid_optimal = dijkstra(grid, start, goal, connectivity=connectivity)

    # Same reachability: Theta* expands the same graph, only parents differ.
    assert theta.success == grid_optimal.success
    if not theta.success:
        return
    assert theta.path[0] == start and theta.path[-1] == goal
    assert theta.cost == pytest.approx(path_cost(theta.path))
    for a, b in zip(theta.path, theta.path[1:], strict=False):
        assert line_of_sight(grid, a, b)
    assert theta.cost >= euclidean(start, goal) - 1e-9
    # Empirical, not a theorem: on these fixed maps Theta* never does worse than
    # the optimal grid path. A regression here means something changed.
    assert theta.cost <= grid_optimal.cost + 1e-9


def test_trace_and_dispatch():
    grid = random_test_grid(1, shape=(15, 15), density=0.15)
    start, goal = corner_endpoints(grid)
    result = theta_star(grid, start, goal, record_trace=True)
    assert result.trace is not None
    assert len(result.trace.expanded) == result.nodes_expanded
    via_plan = plan("theta", grid, start, goal)
    assert via_plan.path == result.path
