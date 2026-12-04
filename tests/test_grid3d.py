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
from gridplan.inflation import inflate
from gridplan.search import astar, dijkstra, greedy_best_first, path_cost, plan
from gridplan.smoothing import line_of_sight, smooth_path, supercover_cells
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


# --- Theta*, smoothing, inflation and D* Lite in 3D -------------------------------------


def touches(cell, a, b):
    """Whether the closed unit cube around ``cell`` touches the segment a-b (exact).

    Slab method: on each axis the segment is inside the cube's slab for an interval
    of t; the segment touches the cube if those intervals and [0, 1] overlap.
    """
    low, high = 0.0, 1.0
    for x, y, c in zip(a, b, cell, strict=True):
        d = y - x
        if d == 0:
            if abs(x - c) > 0.5:
                return False
            continue
        t0, t1 = sorted(((c - 0.5 - x) / d, (c + 0.5 - x) / d))
        low, high = max(low, t0), min(high, t1)
    return low <= high + 1e-12


@pytest.mark.parametrize("seed", range(30))
def test_3d_traversal_covers_exactly_the_touched_cells(seed):
    rng = np.random.default_rng(seed)
    a = tuple(int(v) for v in rng.integers(-4, 5, size=3))
    b = tuple(int(v) for v in rng.integers(-4, 5, size=3))
    if seed % 3 == 0:  # make some lines pass exactly through edges and corners
        b = (a[0] + 2, a[1] + 2, a[2] + (2 if seed % 2 else 1))
    cover = supercover_cells(a, b)
    assert cover[0] == a and cover[-1] == b
    # Every cell the segment passes through (sampled away from cell faces) is covered...
    for t in np.linspace(0.0, 1.0, 3000):
        point = [x + t * (y - x) for x, y in zip(a, b, strict=True)]
        if any(abs((p - 0.5) - round(p - 0.5)) < 1e-6 for p in point):
            continue  # on a face, edge or corner: ambiguous by design
        assert tuple(round(p) for p in point) in cover
    # ...and every covered cell really touches the segment (edge and corner cases too).
    for cell in cover:
        assert touches(cell, a, b), cell


def test_3d_corner_crossing_includes_every_partial_step():
    cover = set(supercover_cells((0, 0, 0), (1, 1, 1)))
    assert cover == {(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)}


def naive_inflate_3d(occupied: np.ndarray, radius: float) -> np.ndarray:
    out = occupied.copy()
    obstacles = np.argwhere(occupied)
    for cell in np.ndindex(occupied.shape):
        gaps = np.maximum(np.abs(obstacles - np.array(cell)) - 0.5, 0.0)
        if len(gaps) and np.sqrt((gaps**2).sum(axis=1)).min() < radius:
            out[cell] = True
    return out


@pytest.mark.parametrize("radius", [0.0, 0.7, 1.0, 1.6])
def test_3d_inflation_matches_naive_definition(radius):
    grid = random_voxel_grid((6, 7, 8), 0.04, seed=3)
    inflated = inflate(grid, radius)
    assert isinstance(inflated, VoxelGrid)
    np.testing.assert_array_equal(inflated.occupied, naive_inflate_3d(grid.occupied, radius))


def test_3d_along_segments_adds_half_a_cube_diagonal():
    grid = random_voxel_grid((6, 7, 8), 0.04, seed=3)
    np.testing.assert_array_equal(
        inflate(grid, 1.0, along_segments=True).occupied,
        inflate(grid, 1.0 + math.sqrt(3) / 2).occupied,
    )


@pytest.mark.parametrize("seed", range(15))
def test_theta_star_and_smoothing_in_3d(seed):
    grid = random_voxel_grid((6, 10, 10), 0.15, seed)
    start, goal = far_corners(grid)
    theta = theta_star(grid, start, goal)
    grid_path = astar(grid, start, goal)
    assert theta.success == grid_path.success
    if not theta.success:
        return
    assert theta.cost == pytest.approx(path_cost(theta.path))
    smoothed = smooth_path(grid, grid_path.path)
    for path in (theta.path, smoothed):
        for a, b in zip(path, path[1:], strict=False):
            assert line_of_sight(grid, a, b)
    assert path_cost(smoothed) <= grid_path.cost + 1e-9
    assert theta.cost <= grid_path.cost + 1e-9  # empirical on these fixed maps


@pytest.mark.parametrize("connectivity", CONNECTIVITIES_3D)
@pytest.mark.parametrize("seed", range(10))
def test_dstar_lite_in_3d_matches_dijkstra(seed, connectivity):
    rng = np.random.default_rng(seed)
    grid = random_voxel_grid((5, 8, 8), 0.2, seed)
    start, goal = far_corners(grid)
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
        cells = {
            (int(rng.integers(0, 5)), int(rng.integers(0, 8)), int(rng.integers(0, 8)))
            for _ in range(8)
        }
        changes = {c: bool(rng.random() < 0.6) for c in cells if c not in (start, goal)}
        for cell, value in changes.items():
            occupied[cell] = value
        planner.update_cells(changes)
        result = planner.plan()
    assert isinstance(planner.grid, VoxelGrid)
