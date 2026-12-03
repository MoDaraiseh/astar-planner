import math

import pytest

from conftest import assert_valid_path, grid_from_rows
from gridplan.grid import SQRT2, Connectivity, OccupancyGrid
from gridplan.heuristics import euclidean, manhattan, octile
from gridplan.search import (
    SearchStatus,
    astar,
    dijkstra,
    greedy_best_first,
    path_cost,
    reconstruct_path,
)

PLANNERS = [astar, dijkstra, greedy_best_first]
FOUR, EIGHT = Connectivity.FOUR, Connectivity.EIGHT

# A wall with one gap; the only route goes through (4, 4).
WALL_WITH_GAP = grid_from_rows(
    [
        "......",
        "......",
        "####.#",
        "......",
        "......",
    ]
)


# --- required edge cases (every planner) ---------------------------------------


@pytest.mark.parametrize("planner", PLANNERS)
@pytest.mark.parametrize("connectivity", [FOUR, EIGHT])
def test_simple_path(planner, connectivity):
    grid = OccupancyGrid.empty(5, 5)
    result = planner(grid, (0, 0), (4, 4), connectivity=connectivity)
    assert result.success
    assert_valid_path(grid, result.path, (0, 0), (4, 4), connectivity)
    assert result.cost == pytest.approx(path_cost(result.path))
    assert result.nodes_expanded >= len(result.path)
    assert result.runtime_s >= 0


@pytest.mark.parametrize("planner", PLANNERS)
def test_no_path_exists(planner, make_grid):
    grid = make_grid(
        [
            "..#..",
            "..#..",
            "..#..",
        ]
    )
    result = planner(grid, (0, 0), (0, 4))
    assert result.status is SearchStatus.NO_PATH
    assert not result.success
    assert result.path == []
    assert result.cost == math.inf
    assert result.nodes_expanded == 6  # it explored the whole left side first


@pytest.mark.parametrize("planner", PLANNERS)
def test_start_equals_goal(planner):
    grid = OccupancyGrid.empty(3, 3)
    result = planner(grid, (1, 1), (1, 1))
    assert result.success
    assert result.path == [(1, 1)]
    assert result.cost == 0.0
    assert result.nodes_expanded == 1


@pytest.mark.parametrize("planner", PLANNERS)
def test_start_inside_obstacle(planner, make_grid):
    grid = make_grid(["#.."])
    result = planner(grid, (0, 0), (0, 2))
    assert result.status is SearchStatus.START_INVALID
    assert result.path == []
    assert result.nodes_expanded == 0


@pytest.mark.parametrize("planner", PLANNERS)
def test_goal_inside_obstacle(planner, make_grid):
    grid = make_grid(["..#"])
    result = planner(grid, (0, 0), (0, 2))
    assert result.status is SearchStatus.GOAL_INVALID
    assert result.cost == math.inf


@pytest.mark.parametrize("planner", PLANNERS)
@pytest.mark.parametrize(("start", "goal"), [((-1, 0), (1, 1)), ((0, 0), (3, 0))])
def test_out_of_bounds_raises(planner, start, goal):
    with pytest.raises(ValueError, match="outside the grid"):
        planner(OccupancyGrid.empty(3, 3), start, goal)


# --- known answers ------------------------------------------------------------


@pytest.mark.parametrize(
    ("connectivity", "expected"),
    # The diagonals into and out of the gap would cut the wall corners, so the
    # gap is entered and left vertically: (3 + sqrt2) + 2 + (3 + sqrt2) with diagonals.
    [(FOUR, 12.0), (EIGHT, 8.0 + 2 * SQRT2)],
)
def test_route_through_gap(connectivity, expected):
    result = astar(WALL_WITH_GAP, (0, 0), (4, 0), connectivity=connectivity)
    assert result.cost == pytest.approx(expected)
    assert (2, 4) in result.path  # the gap
    assert_valid_path(WALL_WITH_GAP, result.path, (0, 0), (4, 0), connectivity)


def test_no_corner_cutting_in_paths(make_grid):
    grid = make_grid(
        [
            "...",
            ".#.",
            "...",
        ]
    )
    # Every diagonal touching the pillar would clip its corner, so these routes use
    # straight steps only: (0,1)->(0,0)->(1,0) costs 2, not sqrt(2); and corner to
    # corner costs 4, not 2 * sqrt(2).
    result = astar(grid, (0, 1), (1, 0), connectivity=EIGHT)
    assert result.cost == pytest.approx(2.0)
    result = astar(grid, (0, 0), (2, 2), connectivity=EIGHT)
    assert result.cost == pytest.approx(4.0)


# --- algorithm behaviour ------------------------------------------------------


@pytest.mark.parametrize(("connectivity", "heuristic"), [(FOUR, manhattan), (EIGHT, octile)])
def test_astar_expands_only_the_path_on_an_empty_grid(connectivity, heuristic):
    # With an exact heuristic and the h tie-break, A* walks straight to the goal.
    grid = OccupancyGrid.empty(20, 20)
    result = astar(grid, (0, 0), (19, 13), heuristic=heuristic, connectivity=connectivity)
    assert result.nodes_expanded == len(result.path)


def test_astar_expands_fewer_nodes_than_dijkstra_with_same_cost():
    grid = OccupancyGrid.empty(30, 30)
    a = astar(grid, (0, 0), (29, 20))
    d = dijkstra(grid, (0, 0), (29, 20))
    assert a.cost == pytest.approx(d.cost)
    assert a.nodes_expanded < d.nodes_expanded


def test_tighter_heuristic_expands_fewer_nodes():
    grid = OccupancyGrid.empty(30, 30)
    loose = astar(grid, (0, 0), (29, 20), heuristic=euclidean)
    tight = astar(grid, (0, 0), (29, 20), heuristic=octile)
    assert tight.nodes_expanded < loose.nodes_expanded


def test_greedy_is_not_optimal():
    # A wall between start and goal: greedy heads straight at the goal, hits the
    # wall, and settles for a worse detour than A* finds.
    grid = grid_from_rows(
        [
            "..........",
            ".#######..",
            ".......#..",
            ".......#..",
            ".......#..",
            ".......#..",
            "..........",
        ]
    )
    start, goal = (4, 0), (4, 9)
    optimal = astar(grid, start, goal, connectivity=EIGHT)
    greedy = greedy_best_first(grid, start, goal, connectivity=EIGHT)
    assert greedy.success
    assert greedy.cost > optimal.cost + 1e-9
    assert greedy.nodes_expanded < optimal.nodes_expanded


def test_weighted_astar_stays_within_bound():
    grid = WALL_WITH_GAP
    optimal = astar(grid, (0, 0), (4, 0))
    weighted = astar(grid, (0, 0), (4, 0), weight=2.0)
    assert optimal.cost <= weighted.cost <= 2.0 * optimal.cost + 1e-9


def test_weight_zero_is_dijkstra():
    grid = WALL_WITH_GAP
    assert astar(grid, (0, 0), (4, 0), weight=0.0).cost == pytest.approx(
        dijkstra(grid, (0, 0), (4, 0)).cost
    )


def test_negative_weight_rejected():
    with pytest.raises(ValueError, match="weight"):
        astar(OccupancyGrid.empty(2, 2), (0, 0), (1, 1), weight=-1.0)


def test_results_are_deterministic():
    first = astar(WALL_WITH_GAP, (0, 0), (4, 0))
    second = astar(WALL_WITH_GAP, (0, 0), (4, 0))
    assert first.path == second.path
    assert first.nodes_expanded == second.nodes_expanded


# --- trace --------------------------------------------------------------------


def test_trace_off_by_default():
    assert astar(OccupancyGrid.empty(3, 3), (0, 0), (2, 2)).trace is None


def test_trace_records_expansion_order():
    result = astar(WALL_WITH_GAP, (0, 0), (4, 0), record_trace=True)
    trace = result.trace
    assert trace is not None
    assert len(trace.expanded) == result.nodes_expanded == len(trace.discovered)
    assert trace.expanded[0] == (0, 0)
    assert trace.expanded[-1] == (4, 0)
    assert len(set(trace.expanded)) == len(trace.expanded)  # nothing expanded twice


def test_trace_open_set():
    result = dijkstra(OccupancyGrid.empty(3, 3), (1, 1), (0, 0), record_trace=True)
    trace = result.trace
    assert trace.open_set_after(0) == {(1, 1)}
    after_one = trace.open_set_after(1)
    assert (1, 1) not in after_one
    assert len(after_one) == 8  # all neighbours of the centre


def test_trace_recorded_on_failure():
    grid = grid_from_rows([".#."])
    result = astar(grid, (0, 0), (0, 2), record_trace=True)
    assert result.status is SearchStatus.NO_PATH
    assert result.trace.expanded == [(0, 0)]


# --- helpers ------------------------------------------------------------------


def test_reconstruct_path():
    came_from = {(0, 1): (0, 0), (1, 1): (0, 1)}
    assert reconstruct_path(came_from, (1, 1)) == [(0, 0), (0, 1), (1, 1)]
    assert reconstruct_path({}, (5, 5)) == [(5, 5)]


def test_path_cost():
    assert path_cost([(0, 0), (0, 1), (1, 2)]) == pytest.approx(1 + SQRT2)
    assert path_cost([(3, 3)]) == 0.0


# --- input validation ---------------------------------------------------------


@pytest.mark.parametrize("weight", [float("nan"), float("inf")])
def test_non_finite_weight_rejected(weight):
    with pytest.raises(ValueError, match="weight"):
        astar(OccupancyGrid.empty(3, 3), (0, 0), (2, 2), weight=weight)


def test_invalid_endpoint_still_records_an_empty_trace(make_grid):
    result = astar(make_grid(["#.."]), (0, 0), (0, 2), record_trace=True)
    assert result.status is SearchStatus.START_INVALID
    assert result.trace is not None
    assert result.trace.expanded == []


def test_reconstruct_path_rejects_a_cycle():
    with pytest.raises(ValueError, match="cycle"):
        reconstruct_path({(0, 0): (0, 1), (0, 1): (0, 0)}, (0, 0))
