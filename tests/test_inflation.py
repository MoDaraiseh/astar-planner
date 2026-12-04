import math

import numpy as np
import pytest

from conftest import grid_from_rows, random_test_grid
from gridplan.grid import Connectivity, OccupancyGrid
from gridplan.inflation import inflate, inflation_footprint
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


# --- clearance along straight segments --------------------------------------------


def min_clearance_along(grid: OccupancyGrid, path, samples_per_cell: int = 40) -> float:
    """Smallest distance (cells) from any sampled point on the path to an obstacle square."""
    obstacles = np.argwhere(grid.occupied).astype(float)
    best = math.inf
    for (r0, c0), (r1, c1) in zip(path, path[1:], strict=False):
        steps = max(2, int(math.dist((r0, c0), (r1, c1)) * samples_per_cell))
        for t in np.linspace(0.0, 1.0, steps):
            r, c = r0 + t * (r1 - r0), c0 + t * (c1 - c0)
            gaps = np.maximum(np.abs(obstacles - (r, c)) - 0.5, 0.0)
            best = min(best, float(np.hypot(gaps[:, 0], gaps[:, 1]).min()))
    return best


def smoothed_paths(radius: float, along_segments: bool, seeds=range(20)):
    from gridplan.maps import corner_endpoints
    from gridplan.smoothing import smooth_path

    for seed in seeds:
        grid = random_test_grid(seed, shape=(40, 40), density=0.03)
        safe = inflate(grid, radius, along_segments=along_segments)
        if safe.occupied.all():
            continue
        start, goal = corner_endpoints(safe)
        result = astar(safe, start, goal)
        if result.success:
            yield grid, smooth_path(safe, result.path)


def test_plain_inflation_can_lose_clearance_along_segments():
    # Documents the problem the option solves: some smoothed segment comes closer
    # than the robot radius on at least one of these fixed maps.
    worst = min(min_clearance_along(g, p) for g, p in smoothed_paths(1.5, False))
    assert worst < 1.5 - 0.2  # 1.23 cells on these maps


def test_along_segments_guarantees_clearance_everywhere():
    paths = list(smoothed_paths(1.5, True))
    assert len(paths) >= 8  # enough maps actually tested (10 on these seeds)
    for grid, path in paths:
        assert min_clearance_along(grid, path) >= 1.5 - 1e-9


def test_along_segments_adds_half_a_cell_diagonal():
    from gridplan.inflation import HALF_CELL_DIAGONAL

    grid = single_obstacle(15)
    assert np.array_equal(
        inflate(grid, 1.0, along_segments=True).occupied,
        inflate(grid, 1.0 + HALF_CELL_DIAGONAL).occupied,
    )
