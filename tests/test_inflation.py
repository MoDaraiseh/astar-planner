import math

import numpy as np
import pytest

from conftest import grid_from_rows, random_test_grid
from gridplan.grid import Connectivity, OccupancyGrid
from gridplan.inflation import inflate, inflation_footprint, obstacle_distance, proximity_costs
from gridplan.search import SearchStatus, astar


def single_obstacle(size: int = 9) -> OccupancyGrid:
    occupied = np.zeros((size, size), dtype=bool)
    occupied[size // 2, size // 2] = True
    return OccupancyGrid(occupied)


def blocked_offsets(grid: OccupancyGrid) -> set[tuple[int, int]]:
    """Blocked cells of an inflated single-obstacle grid, relative to the obstacle."""
    centre = grid.shape[0] // 2
    return {(int(r) - centre, int(c) - centre) for r, c in np.argwhere(grid.occupied)}


def naive_inflate(grid: OccupancyGrid, radius_cells: float) -> np.ndarray:
    """Reference: check every free cell against every obstacle, straight from the definition."""
    obstacles = np.argwhere(grid.occupied)
    result = grid.occupied.copy()
    rows, cols = grid.shape
    for r in range(rows):
        for c in range(cols):
            for o_r, o_c in obstacles:
                gap_r = max(abs(r - o_r) - 0.5, 0.0)
                gap_c = max(abs(c - o_c) - 0.5, 0.0)
                if math.hypot(gap_r, gap_c) < radius_cells:
                    result[r, c] = True
                    break
    return result


# --- footprint geometry ---------------------------------------------------------


@pytest.mark.parametrize("radius", [0.0, 0.3, 0.5])
def test_robot_that_fits_in_a_cell_causes_no_inflation(radius):
    grid = single_obstacle()
    assert blocked_offsets(inflate(grid, radius)) == {(0, 0)}


def test_radius_one_cell_blocks_the_3x3_neighbourhood():
    # Orthogonal neighbour: nearest obstacle edge 0.5 away; diagonal: 0.707. Both < 1.
    expected = {(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)}
    assert blocked_offsets(inflate(single_obstacle(), 1.0)) == expected


def test_touching_is_not_a_collision():
    # At radius 1.5, offset (2, 0) is exactly 1.5 from the obstacle edge: allowed.
    blocked = blocked_offsets(inflate(single_obstacle(), 1.5))
    assert (2, 0) not in blocked
    assert (1, 1) in blocked


def test_slightly_larger_radius_reaches_further():
    blocked = blocked_offsets(inflate(single_obstacle(), 1.6))
    assert (2, 0) in blocked  # 1.5 < 1.6
    assert (2, 1) in blocked  # hypot(1.5, 0.5) = 1.58 < 1.6
    assert (2, 2) not in blocked  # hypot(1.5, 1.5) = 2.12


def test_footprint_is_symmetric_and_centred():
    footprint = inflation_footprint(3.7)
    assert footprint.shape[0] == footprint.shape[1]
    assert footprint.shape[0] % 2 == 1
    np.testing.assert_array_equal(footprint, footprint[::-1, :])
    np.testing.assert_array_equal(footprint, footprint.T)


@pytest.mark.parametrize("radius", [0.0, 0.7, 1.0, 2.5, 3.2])
@pytest.mark.parametrize("seed", range(5))
def test_matches_naive_definition(seed, radius):
    grid = random_test_grid(seed, shape=(14, 17), density=0.08)
    np.testing.assert_array_equal(inflate(grid, radius).occupied, naive_inflate(grid, radius))


# --- units and metadata ---------------------------------------------------------


def test_radius_is_in_metres_using_resolution():
    occupied = np.zeros((11, 11), dtype=bool)
    occupied[5, 5] = True
    grid = OccupancyGrid(occupied, resolution=0.1, origin=(2.0, -1.0))
    in_metres = inflate(grid, 0.25)  # 2.5 cells
    np.testing.assert_array_equal(in_metres.occupied, inflate(single_obstacle(11), 2.5).occupied)
    assert in_metres.resolution == 0.1
    assert in_metres.origin == (2.0, -1.0)


def test_original_grid_unchanged_and_obstacles_kept():
    grid = random_test_grid(0)
    before = grid.occupied.copy()
    inflated = inflate(grid, 1.2)
    np.testing.assert_array_equal(grid.occupied, before)
    assert np.all(inflated.occupied[grid.occupied])  # every real obstacle still blocked


def test_larger_radius_never_frees_cells():
    grid = random_test_grid(3)
    small, large = inflate(grid, 1.0), inflate(grid, 2.0)
    assert np.all(large.occupied[small.occupied])


def test_negative_radius_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        inflate(OccupancyGrid.empty(3, 3), -0.1)


def test_border_as_obstacle():
    grid = OccupancyGrid.empty(7, 7)
    assert not inflate(grid, 1.0).occupied.any()
    bordered = inflate(grid, 1.0, border_is_obstacle=True)
    assert bordered.occupied[0, :].all()
    assert bordered.occupied[:, -1].all()
    assert not bordered.occupied[1:-1, 1:-1].any()


# --- planning with inflation ----------------------------------------------------

DOOR = grid_from_rows(
    [
        "...........",
        "...........",
        "#####..####",  # a 2-cell-wide door
        "...........",
        "...........",
    ]
)


def test_small_robot_fits_through_door():
    result = astar(inflate(DOOR, 0.5), (0, 0), (4, 10), connectivity=Connectivity.FOUR)
    assert result.success


def test_large_robot_cannot_fit_through_door():
    # A 2-cell door needs radius <= 1 cell; at 1.2 the door is sealed.
    result = astar(inflate(DOOR, 1.2), (0, 5), (4, 5))
    assert result.status is SearchStatus.NO_PATH


def test_start_in_inflation_zone_is_invalid():
    # (1, 0) is free on the real map but within 1.0 of the wall below it.
    assert DOOR.is_free((1, 0))
    result = astar(inflate(DOOR, 1.0), (1, 0), (4, 10))
    assert result.status is SearchStatus.START_INVALID


def test_inflated_path_keeps_clearance():
    # Sparse map, seed chosen so the inflated map is solvable (checked below).
    grid = random_test_grid(3, shape=(30, 30), density=0.04)
    radius = 1.5
    inflated = inflate(grid, radius)
    free = np.argwhere(~inflated.occupied)
    start, goal = tuple(map(int, free[0])), tuple(map(int, free[-1]))
    result = astar(inflated, start, goal)
    assert result.success
    assert len(result.path) > 20
    obstacles = np.argwhere(grid.occupied)
    for r, c in result.path:
        gaps = np.maximum(np.abs(obstacles - (r, c)) - 0.5, 0.0)
        assert np.hypot(gaps[:, 0], gaps[:, 1]).min() >= radius


# --- validation ---------------------------------------------------------------


@pytest.mark.parametrize("radius", [float("nan"), float("inf")])
def test_non_finite_radius_rejected(radius):
    with pytest.raises(ValueError, match="robot_radius"):
        inflate(OccupancyGrid.empty(3, 3), radius)


def test_huge_radius_blocks_the_map_without_a_huge_kernel():
    grid = random_test_grid(0, shape=(12, 12), density=0.05)
    assert inflate(grid, 1e6).occupied.all()


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_distance_and_cost_parameters_rejected(bad):
    grid = OccupancyGrid.empty(3, 3)
    with pytest.raises(ValueError, match="max_distance"):
        obstacle_distance(grid, bad)
    with pytest.raises(ValueError, match="radius"):
        proximity_costs(grid, bad)
    with pytest.raises(ValueError, match="decay"):
        proximity_costs(grid, 1.0, decay=bad)
