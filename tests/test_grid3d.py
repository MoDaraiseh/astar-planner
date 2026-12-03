import math

import numpy as np
import pytest

from conftest import assert_valid_path, random_test_grid, reference_costs
from gridplan.dstar_lite import DStarLite
from gridplan.grid import Connectivity, OccupancyGrid
from gridplan.grid3d import VoxelGrid, random_voxel_grid
from gridplan.heuristics import (
    ADMISSIBLE,
    HEURISTICS,
    default_heuristic,
    manhattan,
    octile,
)
from gridplan.search import astar, dijkstra, greedy_best_first, path_cost, plan
from gridplan.smoothing import smooth_path
from gridplan.theta_star import theta_star

SIX, EIGHTEEN, TWENTY_SIX = Connectivity.SIX, Connectivity.EIGHTEEN, Connectivity.TWENTY_SIX
CONNECTIVITIES_3D = [SIX, EIGHTEEN, TWENTY_SIX]


def far_corners(grid: VoxelGrid):
    free = np.argwhere(~grid.occupied)
    return tuple(int(v) for v in free[0]), tuple(int(v) for v in free[-1])


# --- the grid -------------------------------------------------------------------


def test_construction_and_bounds():
    grid = VoxelGrid.empty(2, 3, 4)
    assert grid.shape == (2, 3, 4)
    assert grid.in_bounds((1, 2, 3))
    assert not grid.in_bounds((2, 0, 0))
    assert not grid.in_bounds((0, 0))  # wrong dimension
    with pytest.raises(ValueError, match="3D"):
        VoxelGrid(np.zeros((3, 3), dtype=bool))
    with pytest.raises(ValueError, match="resolution"):
        VoxelGrid(np.zeros((1, 1, 1), dtype=bool), resolution=0)


def test_grid_is_a_read_only_copy():
    source = np.zeros((2, 2, 2), dtype=bool)
    grid = VoxelGrid(source)
    source[0, 0, 0] = True
    assert grid.is_free((0, 0, 0))
    with pytest.raises(ValueError):
        grid.occupied[0, 0, 0] = True


def test_from_layers_and_layer():
    a = OccupancyGrid.from_array([[0, 1], [0, 0]])
    b = OccupancyGrid.from_array([[1, 1], [0, 0]])
    grid = VoxelGrid.from_layers([a, b])
    assert grid.shape == (2, 2, 2)
    np.testing.assert_array_equal(grid.layer(1).occupied, b.occupied)
    with pytest.raises(ValueError, match="same shape"):
        VoxelGrid.from_layers([a, OccupancyGrid.empty(3, 3)])
    with pytest.raises(ValueError, match="at least one"):
        VoxelGrid.from_layers([])


@pytest.mark.parametrize(("connectivity", "count"), [(SIX, 6), (EIGHTEEN, 18), (TWENTY_SIX, 26)])
def test_move_counts_and_costs(connectivity, count):
    moves = list(VoxelGrid.empty(3, 3, 3).neighbors((1, 1, 1), connectivity))
    assert len(moves) == count
    for (layer, row, col), cost in moves:
        axes = sum(1 for v, c in zip((layer, row, col), (1, 1, 1), strict=True) if v != c)
        assert cost == pytest.approx(math.sqrt(axes))


@pytest.mark.parametrize(
    "blocker", [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
)
def test_corner_diagonal_needs_every_partial_step_free(blocker):
    occupied = np.zeros((2, 2, 2), dtype=bool)
    occupied[blocker] = True
    targets = {cell for cell, _ in VoxelGrid(occupied).neighbors((0, 0, 0), TWENTY_SIX)}
    assert (1, 1, 1) not in targets


def test_edge_diagonal_needs_both_face_cells_free():
    occupied = np.zeros((1, 2, 2), dtype=bool)
    occupied[0, 1, 0] = True
    targets = {cell for cell, _ in VoxelGrid(occupied).neighbors((0, 0, 0), EIGHTEEN)}
    assert (0, 1, 1) not in targets


def test_single_layer_matches_2d_rules():
    flat = random_test_grid(4, shape=(9, 9), density=0.3)
    voxels = VoxelGrid.from_layers([flat])
    for r in range(9):
        for c in range(9):
            moves_2d = {(cell, cost) for cell, cost in flat.neighbors((r, c), Connectivity.EIGHT)}
            moves_3d = {
                ((row, col), cost) for (_, row, col), cost in voxels.neighbors((0, r, c), EIGHTEEN)
            }
            assert moves_3d == moves_2d


def test_connectivity_must_match_dimension():
    with pytest.raises(ValueError, match="3D grids"):
        list(OccupancyGrid.empty(3, 3).neighbors((1, 1), TWENTY_SIX))
    with pytest.raises(ValueError, match="2D grids"):
        list(VoxelGrid.empty(2, 2, 2).neighbors((0, 0, 0), Connectivity.EIGHT))
    with pytest.raises(ValueError, match="2D grids"):
        astar(VoxelGrid.empty(2, 2, 2), (0, 0, 0), (1, 1, 1), connectivity=Connectivity.FOUR)


def test_random_voxel_grid():
    a = random_voxel_grid((5, 6, 7), 0.3, seed=1)
    b = random_voxel_grid((5, 6, 7), 0.3, seed=1)
    np.testing.assert_array_equal(a.occupied, b.occupied)
    full = random_voxel_grid((3, 3, 3), 1.0, seed=0, keep_free=[(0, 0, 0)])
    assert full.is_free((0, 0, 0))
    assert full.occupied.sum() == 26
    with pytest.raises(ValueError, match="density"):
        random_voxel_grid((2, 2, 2), 2.0, seed=0)


# --- heuristics in 3D -----------------------------------------------------------


def test_octile_3d_value():
    # offsets sorted 6 >= 5 >= 4: 4 corner diagonals, 1 edge diagonal, 1 straight step
    assert octile((0, 0, 0), (4, 5, 6)) == pytest.approx(4 * math.sqrt(3) + math.sqrt(2) + 1)


def test_default_heuristics_3d():
    assert default_heuristic(SIX) is manhattan
    assert default_heuristic(EIGHTEEN) is octile
    assert default_heuristic(TWENTY_SIX) is octile


def cases_3d():
    for connectivity in CONNECTIVITIES_3D:
        for name in sorted(ADMISSIBLE[connectivity]):
            yield pytest.param(name, connectivity, id=f"{name}-{connectivity.name}")


@pytest.mark.parametrize(("name", "connectivity"), list(cases_3d()))
@pytest.mark.parametrize("seed", range(4))
def test_3d_heuristics_admissible(seed, name, connectivity):
    grid = random_voxel_grid((6, 7, 8), 0.2, seed)
    goal = far_corners(grid)[0]
    h = HEURISTICS[name]
    for cell, cost in reference_costs(grid, goal, connectivity).items():
        assert h(cell, goal) <= cost + 1e-9


@pytest.mark.parametrize(("name", "connectivity"), list(cases_3d()))
def test_3d_heuristics_consistent(name, connectivity):
    grid = VoxelGrid.empty(4, 4, 4)
    goal, h = (3, 1, 2), HEURISTICS[name]
    for cell in np.ndindex(grid.shape):
        for neighbor, step in grid.neighbors(cell, connectivity):
            assert h(cell, goal) <= step + h(neighbor, goal) + 1e-9


@pytest.mark.parametrize("connectivity", [EIGHTEEN, TWENTY_SIX])
def test_manhattan_overestimates_with_3d_diagonals(connectivity):
    true_cost = reference_costs(VoxelGrid.empty(3, 3, 3), (0, 0, 0), connectivity)
    assert manhattan((1, 1, 0), (0, 0, 0)) > true_cost[(1, 1, 0)]


def test_octile_exact_on_empty_26_grid():
    true_cost = reference_costs(VoxelGrid.empty(5, 5, 5), (0, 0, 0), TWENTY_SIX)
    for cell, cost in true_cost.items():
        assert octile(cell, (0, 0, 0)) == pytest.approx(cost)


# --- planning in 3D -------------------------------------------------------------


@pytest.mark.parametrize("connectivity", CONNECTIVITIES_3D)
@pytest.mark.parametrize("seed", range(20))
def test_astar_optimal_in_3d(seed, connectivity):
    grid = random_voxel_grid((6, 10, 10), 0.2, seed)
    start, goal = far_corners(grid)
    a = astar(grid, start, goal, connectivity=connectivity)
    d = dijkstra(grid, start, goal, connectivity=connectivity)
    truth = reference_costs(grid, start, connectivity).get(goal)
    assert a.success == (truth is not None)
    if a.success:
        assert a.cost == pytest.approx(d.cost) == pytest.approx(truth)
        assert a.nodes_expanded <= d.nodes_expanded
        assert_valid_path(grid, a.path, start, goal, connectivity)
        assert path_cost(a.path) == pytest.approx(a.cost)


@pytest.mark.parametrize(
    ("connectivity_3d", "connectivity_2d"),
    [(SIX, Connectivity.FOUR), (EIGHTEEN, Connectivity.EIGHT), (TWENTY_SIX, Connectivity.EIGHT)],
)
@pytest.mark.parametrize("seed", range(10))
def test_stacked_identical_layers_match_2d(seed, connectivity_3d, connectivity_2d):
    """Projecting a 3D route onto one layer gives a legal 2D route that is no longer,
    so stacking identical layers cannot beat the 2D optimum."""
    flat = random_test_grid(seed, shape=(12, 12), density=0.2)
    free = np.argwhere(~flat.occupied)
    start2, goal2 = tuple(map(int, free[0])), tuple(map(int, free[-1]))
    stacked = VoxelGrid.from_layers([flat] * 3)
    r2 = dijkstra(flat, start2, goal2, connectivity=connectivity_2d)
    r3 = astar(stacked, (1, *start2), (1, *goal2), connectivity=connectivity_3d)
    assert r3.success == r2.success
    if r2.success:
        assert r3.cost == pytest.approx(r2.cost)


def test_default_connectivity_is_26_in_3d():
    grid = VoxelGrid.empty(3, 3, 3)
    assert astar(grid, (0, 0, 0), (2, 2, 2)).cost == pytest.approx(2 * math.sqrt(3))
    assert plan("greedy", grid, (0, 0, 0), (2, 2, 2)).success
    assert greedy_best_first(grid, (0, 0, 0), (2, 2, 2)).success


def test_2d_only_algorithms_reject_voxels():
    grid = VoxelGrid.empty(2, 2, 2)
    with pytest.raises(ValueError, match="2D"):
        theta_star(grid, (0, 0, 0), (1, 1, 1))
    with pytest.raises(ValueError, match="2D"):
        DStarLite(grid, (0, 0, 0), (1, 1, 1))
    with pytest.raises(ValueError, match="2D"):
        smooth_path(grid, [(0, 0, 0), (0, 0, 1), (0, 1, 1)])


# --- metadata and validation ----------------------------------------------------


def test_from_layers_keeps_the_origin_and_rejects_mixed_resolutions():
    bottom = OccupancyGrid(np.zeros((2, 2), dtype=bool), resolution=0.1, origin=(10.0, -4.0))
    top = OccupancyGrid(np.zeros((2, 2), dtype=bool), resolution=0.1, origin=(10.0, -4.0))
    stacked = VoxelGrid.from_layers([bottom, top])
    assert stacked.origin == (10.0, -4.0, 0.0)
    assert stacked.resolution == 0.1
    with pytest.raises(ValueError, match="same resolution"):
        VoxelGrid.from_layers([bottom, OccupancyGrid.empty(2, 2)])


def test_layer_index_is_validated():
    grid = VoxelGrid.empty(3, 4, 5)
    with pytest.raises(IndexError, match="layer"):
        grid.layer(-1)
    with pytest.raises(IndexError, match="layer"):
        grid.layer(3)


def test_random_voxel_grid_rejects_out_of_bounds_keep_free():
    with pytest.raises(ValueError, match="keep_free"):
        random_voxel_grid((3, 3, 3), 1.0, seed=0, keep_free=[(-1, 0, 0)])
    with pytest.raises(ValueError, match="keep_free"):
        random_voxel_grid((3, 3, 3), 1.0, seed=0, keep_free=[(0, 0)])
