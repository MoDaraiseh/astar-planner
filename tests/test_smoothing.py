import math

import numpy as np
import pytest

from conftest import grid_from_rows, random_test_grid
from gridplan.grid import Connectivity, OccupancyGrid
from gridplan.heuristics import euclidean
from gridplan.inflation import inflate
from gridplan.maps import corner_endpoints
from gridplan.search import astar, path_cost
from gridplan.smoothing import line_of_sight, segment_cost, smooth_path, supercover_cells

# --- supercover traversal -------------------------------------------------------


def sampled_cells(a, b, samples=4000):
    """Reference: cells containing points sampled densely along the segment.

    Points landing within 1e-9 of a cell boundary are skipped, so the reference
    never has to decide which side of a boundary a point is on.
    """
    cells = set()
    for t in np.linspace(0.0, 1.0, samples):
        r = a[0] + t * (b[0] - a[0])
        c = a[1] + t * (b[1] - a[1])
        if min(abs(r - 0.5 - math.floor(r - 0.5)), abs(c - 0.5 - math.floor(c - 0.5))) < 1e-9:
            continue
        cells.add((math.floor(r + 0.5), math.floor(c + 0.5)))
    return cells


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((0, 0), (0, 0), [(0, 0)]),
        ((0, 0), (0, 3), [(0, 0), (0, 1), (0, 2), (0, 3)]),
        ((3, 1), (0, 1), [(3, 1), (2, 1), (1, 1), (0, 1)]),
        ((0, 0), (2, 1), [(0, 0), (1, 0), (1, 1), (2, 1)]),
    ],
)
def test_supercover_known_lines(a, b, expected):
    assert supercover_cells(a, b) == expected


def test_supercover_includes_both_sides_of_a_corner():
    # The diagonal (0,0)->(1,1) passes exactly through the corner they share.
    assert set(supercover_cells((0, 0), (1, 1))) == {(0, 0), (1, 0), (0, 1), (1, 1)}
    # (0,0)->(1,3) passes through the corner at (0.5, 1.5).
    assert {(1, 1), (0, 2)} <= set(supercover_cells((0, 0), (1, 3)))


@pytest.mark.parametrize("seed", range(40))
def test_supercover_matches_dense_sampling(seed):
    rng = np.random.default_rng(seed)
    a, b = (tuple(int(x) for x in rng.integers(-8, 9, size=2)) for _ in range(2))
    cover = set(supercover_cells(a, b))
    sampled = sampled_cells(a, b)
    assert sampled <= cover  # nothing the segment passes through is missed
    # Extra cells may only come from exact corner crossings. When the segment
    # crosses the corner shared by cells X and Y (diagonal neighbours, both
    # sampled), the two side cells are extras: each is orthogonally adjacent to
    # both X and Y, and the opposite side cell is in the cover too.
    for extra in cover - sampled:
        r, c = extra
        assert any(
            (r + dr, c) in sampled and (r, c + dc) in sampled and (r + dr, c + dc) in cover
            for dr in (-1, 1)
            for dc in (-1, 1)
        ), f"{extra} is not a corner side cell"


@pytest.mark.parametrize("seed", range(10))
def test_supercover_is_symmetric(seed):
    rng = np.random.default_rng(100 + seed)
    a, b = (tuple(int(x) for x in rng.integers(0, 20, size=2)) for _ in range(2))
    assert set(supercover_cells(a, b)) == set(supercover_cells(b, a))


# --- line of sight --------------------------------------------------------------


def test_line_of_sight_blocked_by_obstacle(make_grid):
    grid = make_grid(["..#..", "....."])
    assert not line_of_sight(grid, (0, 0), (0, 4))
    assert line_of_sight(grid, (1, 0), (1, 4))


def test_no_seeing_between_diagonal_obstacles(make_grid):
    grid = make_grid([".#", "#."])
    assert not line_of_sight(grid, (0, 0), (1, 1))


def test_corner_touching_one_obstacle_is_blocked(make_grid):
    # Conservative, like the planners' no-corner-cutting rule.
    grid = make_grid(["..", "#."])
    assert not line_of_sight(grid, (0, 0), (1, 1))


def test_line_of_sight_out_of_bounds_raises():
    with pytest.raises(ValueError, match="outside"):
        line_of_sight(OccupancyGrid.empty(3, 3), (0, 0), (5, 5))


# --- smooth_path ----------------------------------------------------------------


def test_short_paths_unchanged():
    grid = OccupancyGrid.empty(3, 3)
    assert smooth_path(grid, []) == []
    assert smooth_path(grid, [(1, 1)]) == [(1, 1)]
    assert smooth_path(grid, [(0, 0), (0, 1)]) == [(0, 0), (0, 1)]


def test_open_ground_becomes_one_straight_segment():
    grid = OccupancyGrid.empty(10, 10)
    result = astar(grid, (0, 0), (9, 6), connectivity=Connectivity.FOUR)
    assert result.cost == 15.0
    smoothed = smooth_path(grid, result.path)
    assert smoothed == [(0, 0), (9, 6)]
    assert path_cost(smoothed) == pytest.approx(euclidean((0, 0), (9, 6)))


def test_bends_around_an_obstacle():
    grid = grid_from_rows(
        [
            "........",
            "........",
            "..####..",
            "..####..",
            "........",
        ]
    )
    result = astar(grid, (3, 0), (3, 7))
    smoothed = smooth_path(grid, result.path)
    assert 2 < len(smoothed) < len(result.path)
    assert path_cost(smoothed) < result.cost


@pytest.mark.parametrize("connectivity", [Connectivity.FOUR, Connectivity.EIGHT])
@pytest.mark.parametrize("seed", range(25))
def test_smoothing_properties_on_random_maps(seed, connectivity):
    grid = random_test_grid(seed, shape=(25, 25), density=0.2)
    start, goal = corner_endpoints(grid)
    result = astar(grid, start, goal, connectivity=connectivity)
    if not result.success:
        assert smooth_path(grid, result.path) == []
        return
    smoothed = smooth_path(grid, result.path)

    assert smoothed[0] == start and smoothed[-1] == goal
    # Waypoints are a subsequence of the original path.
    positions = [result.path.index(w) for w in smoothed]
    assert positions == sorted(positions)
    # Every segment is collision-free.
    for a, b in zip(smoothed, smoothed[1:], strict=False):
        assert line_of_sight(grid, a, b)
    # Never longer than the grid path, never shorter than a straight line.
    assert path_cost(smoothed) <= result.cost + 1e-9
    assert path_cost(smoothed) >= euclidean(start, goal) - 1e-9


def test_smoothing_on_inflated_grid_stays_out_of_inflation_zone():
    grid = random_test_grid(3, shape=(30, 30), density=0.04)
    inflated = inflate(grid, 1.5)
    start, goal = corner_endpoints(inflated)
    result = astar(inflated, start, goal)
    assert result.success
    smoothed = smooth_path(inflated, result.path)
    for a, b in zip(smoothed, smoothed[1:], strict=False):
        assert all(inflated.is_free(cell) for cell in supercover_cells(a, b))


# --- smoothing another grid's path -------------------------------------------------


def test_smooth_path_rejects_a_path_through_the_inflation_zone():
    grid = grid_from_rows([".....", "..#..", "....."])
    inflated = inflate(grid, 1.0)  # blocks the 3x3 around the obstacle
    path = [(0, 0), (0, 1), (0, 2), (0, 3)]  # legal on the plain grid
    assert all(grid.is_free(cell) for cell in path)
    with pytest.raises(ValueError, match="blocked"):
        smooth_path(inflated, path)


def test_smooth_path_rejects_cells_outside_the_grid():
    with pytest.raises(ValueError, match="outside"):
        smooth_path(OccupancyGrid.empty(3, 3), [(0, 0), (-1, 0), (0, 1)])


def test_smooth_path_rejects_a_two_cell_step_through_a_wall():
    with pytest.raises(ValueError, match="line of sight"):
        smooth_path(grid_from_rows([".#."]), [(0, 0), (0, 2)])


def test_segment_cost_rejects_out_of_bounds_cells():
    grid = OccupancyGrid.empty(3, 3).with_costs(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="outside"):
        segment_cost(grid, (0, 0), (3, 0))
