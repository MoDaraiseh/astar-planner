import math

import numpy as np
import pytest

from gridplan.grid import SQRT2, Connectivity, OccupancyGrid


def neighbor_set(grid, cell, connectivity):
    return set(grid.neighbors(cell, connectivity))


# --- construction -----------------------------------------------------------


def test_shape_and_bounds():
    grid = OccupancyGrid.empty(3, 5)
    assert grid.shape == (3, 5)
    assert grid.in_bounds((0, 0))
    assert grid.in_bounds((2, 4))
    for outside in [(-1, 0), (0, -1), (3, 0), (0, 5)]:
        assert not grid.in_bounds(outside)


def test_rejects_non_2d_input():
    with pytest.raises(ValueError, match="2D"):
        OccupancyGrid(np.zeros(4, dtype=bool))


def test_rejects_non_positive_resolution():
    with pytest.raises(ValueError, match="resolution"):
        OccupancyGrid(np.zeros((2, 2), dtype=bool), resolution=0.0)


def test_grid_is_a_read_only_copy():
    source = np.zeros((2, 2), dtype=bool)
    grid = OccupancyGrid(source)
    source[0, 0] = True  # mutating the input must not leak into the grid
    assert grid.is_free((0, 0))
    with pytest.raises(ValueError):
        grid.occupied[0, 0] = True


def test_is_free(make_grid):
    grid = make_grid([".#", ".."])
    assert grid.is_free((0, 0))
    assert not grid.is_free((0, 1))
    assert not grid.is_free((5, 5))  # out of bounds counts as not free


# --- neighbors --------------------------------------------------------------


def test_four_connected_center_has_four_unit_neighbors():
    grid = OccupancyGrid.empty(3, 3)
    assert neighbor_set(grid, (1, 1), Connectivity.FOUR) == {
        ((0, 1), 1.0),
        ((2, 1), 1.0),
        ((1, 0), 1.0),
        ((1, 2), 1.0),
    }


def test_eight_connected_center_has_diagonals_costing_sqrt2():
    grid = OccupancyGrid.empty(3, 3)
    result = neighbor_set(grid, (1, 1), Connectivity.EIGHT)
    assert len(result) == 8
    diagonal_costs = [cost for (r, c), cost in result if r != 1 and c != 1]
    assert diagonal_costs == pytest.approx([SQRT2] * 4)
    assert math.isclose(SQRT2, math.sqrt(2))


def test_corner_cell_only_gets_in_bounds_neighbors():
    grid = OccupancyGrid.empty(3, 3)
    cells = {cell for cell, _ in grid.neighbors((0, 0), Connectivity.EIGHT)}
    assert cells == {(1, 0), (0, 1), (1, 1)}


def test_obstacles_are_not_neighbors(make_grid):
    grid = make_grid(
        [
            ".#.",
            "...",
            "...",
        ]
    )
    cells = {cell for cell, _ in grid.neighbors((1, 1), Connectivity.FOUR)}
    assert (0, 1) not in cells
    assert len(cells) == 3


def test_diagonal_blocked_when_one_side_is_an_obstacle(make_grid):
    grid = make_grid(
        [
            "..",
            "#.",
        ]
    )
    # (0,0) -> (1,1) would brush the corner of the obstacle at (1,0).
    cells = {cell for cell, _ in grid.neighbors((0, 0), Connectivity.EIGHT)}
    assert (1, 1) not in cells
    assert cells == {(0, 1)}


def test_no_squeezing_between_diagonal_obstacles(make_grid):
    grid = make_grid(
        [
            ".#",
            "#.",
        ]
    )
    # The two free cells touch only at a corner, so they are not connected at all.
    assert list(grid.neighbors((0, 0), Connectivity.EIGHT)) == []
    assert list(grid.neighbors((1, 1), Connectivity.EIGHT)) == []


def test_neighbor_order_is_deterministic():
    grid = OccupancyGrid.empty(3, 3)
    first = list(grid.neighbors((1, 1), Connectivity.EIGHT))
    second = list(grid.neighbors((1, 1), Connectivity.EIGHT))
    assert first == second


# --- validation ---------------------------------------------------------------


@pytest.mark.parametrize("resolution", [float("nan"), float("inf")])
def test_rejects_non_finite_resolution(resolution):
    with pytest.raises(ValueError, match="resolution"):
        OccupancyGrid(np.zeros((2, 2), dtype=bool), resolution=resolution)


def test_with_costs_accepts_an_empty_grid():
    grid = OccupancyGrid.empty(0, 5).with_costs(np.zeros((0, 5)))
    assert grid.costs is not None and grid.costs.shape == (0, 5)


def test_neighbors_outside_the_grid_raise():
    with pytest.raises(ValueError, match="outside"):
        list(OccupancyGrid.empty(3, 3).neighbors((-1, 0)))


def test_free_neighbors_rejects_3d_connectivity():
    from gridplan.grid import free_neighbors

    with pytest.raises(ValueError, match="3D"):
        list(free_neighbors(np.zeros((3, 3), dtype=bool), (1, 1), Connectivity.SIX))
