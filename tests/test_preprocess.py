"""Tests for map preprocessing: downsampling and snapping to free space."""

import numpy as np
import pytest

from conftest import grid_from_rows, random_test_grid
from gridplan.grid import OccupancyGrid
from gridplan.inflation import inflate
from gridplan.preprocess import downsample, nearest_free
from gridplan.search import SearchStatus, astar

# --- downsample ---------------------------------------------------------------


def test_factor_one_returns_the_grid_unchanged():
    grid = random_test_grid(0)
    assert downsample(grid, 1) is grid


@pytest.mark.parametrize("factor", [0, -1, 2.5])
def test_factor_must_be_a_positive_integer(factor):
    with pytest.raises(ValueError, match="integer >= 1"):
        downsample(OccupancyGrid.empty(4, 4), factor)


def test_any_obstacle_makes_the_coarse_cell_blocked():
    grid = grid_from_rows(["....", ".#..", "....", "...."])
    coarse = downsample(grid, 2)
    assert coarse.shape == (2, 2)
    assert coarse.occupied.tolist() == [[True, False], [False, False]]


def test_odd_size_is_padded_free():
    grid = grid_from_rows([".#.", "###", "..."])
    coarse = downsample(grid, 2)
    assert coarse.shape == (2, 2)
    # The second column of blocks reaches past the map, which pads as free.
    assert coarse.occupied.tolist() == [[True, True], [False, False]]


def test_resolution_follows_the_factor_and_the_origin_is_kept():
    grid = OccupancyGrid(np.zeros((4, 6), dtype=bool), resolution=0.05, origin=(2.0, -1.0))
    coarse = downsample(grid, 2)
    assert coarse.shape == (2, 3)
    assert coarse.resolution == pytest.approx(0.1)
    assert coarse.origin == (2.0, -1.0)


def test_costs_keep_the_maximum_and_the_weight():
    costs = np.arange(16.0).reshape(4, 4) / 15.0
    grid = OccupancyGrid.empty(4, 4).with_costs(costs, weight=2.0)
    coarse = downsample(grid, 2)
    assert coarse.costs is not None
    expected = costs.reshape(2, 2, 2, 2).max(axis=(1, 3))
    np.testing.assert_allclose(coarse.costs, expected)
    assert coarse.cost_weight == 2.0


@pytest.mark.parametrize("seed", range(5))
def test_every_coarse_cell_is_the_or_of_its_block(seed):
    grid = random_test_grid(seed, shape=(12, 20), density=0.2)
    coarse = downsample(grid, 4)
    for row in range(coarse.shape[0]):
        for col in range(coarse.shape[1]):
            block = grid.occupied[row * 4 : (row + 1) * 4, col * 4 : (col + 1) * 4]
            assert coarse.occupied[row, col] == block.any()


# --- nearest_free -------------------------------------------------------------


def test_free_cell_is_returned_unchanged():
    assert nearest_free(OccupancyGrid.empty(5, 5), (2, 3)) == (2, 3)


def test_blocked_cell_snaps_to_a_neighbour():
    grid = grid_from_rows(["...", ".#.", "..."])
    assert nearest_free(grid, (1, 1)) == (0, 1)


def test_the_euclidean_nearest_wins_over_the_first_one_reached():
    # From (0,0), the diagonal-search order reaches (2,1) before (0,2), but
    # (0,2) is 2 cells away and (2,1) is hypot(2, 1) = 2.24.
    grid = grid_from_rows(["##.", "###", "#.#"])
    assert nearest_free(grid, (0, 0)) == (0, 2)


def test_max_distance_limits_the_search():
    grid = grid_from_rows(["##."])  # the only free cell is 2 cells away
    assert nearest_free(grid, (0, 0)) == (0, 2)
    assert nearest_free(grid, (0, 0), max_distance=1.5) is None
    assert nearest_free(grid, (0, 0), max_distance=2.0) == (0, 2)


def test_max_distance_is_in_metres():
    grid = OccupancyGrid(np.array([[True, False]]), resolution=0.5)
    assert nearest_free(grid, (0, 0), max_distance=0.4) is None
    assert nearest_free(grid, (0, 0), max_distance=0.5) == (0, 1)


def test_no_free_cell_at_all_returns_none():
    assert nearest_free(OccupancyGrid.from_array([[True, True]]), (0, 0)) is None


def test_out_of_bounds_and_non_integer_cells_are_rejected():
    grid = OccupancyGrid.empty(3, 3)
    with pytest.raises(ValueError, match="outside"):
        nearest_free(grid, (3, 0))
    with pytest.raises(ValueError, match="integers"):
        nearest_free(grid, (1.5, 0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_distance"):
        nearest_free(grid, (0, 0), max_distance=0.0)


def test_snapping_a_blocked_start_restores_planning():
    occupied = np.zeros((7, 7), dtype=bool)
    occupied[3, 3] = True
    inflated = inflate(OccupancyGrid(occupied), 1.0)  # blocks the 3x3 around the obstacle
    start = (3, 3)
    assert astar(inflated, start, (6, 6)).status is SearchStatus.START_INVALID
    snapped = nearest_free(inflated, start)
    assert snapped == (1, 3)
    assert astar(inflated, snapped, (6, 6)).success
