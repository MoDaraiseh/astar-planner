import numpy as np
import pytest

from conftest import assert_valid_path, grid_from_rows, random_test_grid
from gridplan.dstar_lite import DStarLite, navigate
from gridplan.grid import Connectivity, OccupancyGrid
from gridplan.maps import corner_endpoints, load_ascii
from gridplan.search import SearchStatus, dijkstra, path_cost

MAPS = "maps"


def assert_matches_dijkstra(result, grid, start, goal, connectivity):
    reference = dijkstra(grid, start, goal, connectivity=connectivity)
    assert result.status == reference.status
    if reference.success:
        assert result.cost == pytest.approx(reference.cost)
        assert_valid_path(grid, result.path, start, goal, connectivity)
        assert path_cost(result.path) == pytest.approx(result.cost)


# --- initial plan ---------------------------------------------------------------


@pytest.mark.parametrize("connectivity", [Connectivity.FOUR, Connectivity.EIGHT])
@pytest.mark.parametrize("seed", range(25))
def test_initial_plan_is_optimal(seed, connectivity):
    grid = random_test_grid(seed, shape=(20, 20), density=0.2)
    start, goal = corner_endpoints(grid)
    result = DStarLite(grid, start, goal, connectivity=connectivity).plan()
    assert_matches_dijkstra(result, grid, start, goal, connectivity)


def test_edge_cases(make_grid):
    grid = make_grid(["#..", "...", "..#"])
    assert DStarLite(grid, (1, 1), (1, 1)).plan().path == [(1, 1)]
    assert DStarLite(grid, (0, 0), (1, 1)).plan().status is SearchStatus.START_INVALID
    assert DStarLite(grid, (1, 1), (2, 2)).plan().status is SearchStatus.GOAL_INVALID
    with pytest.raises(ValueError, match="outside"):
        DStarLite(grid, (0, 1), (5, 5))
    with pytest.raises(ValueError, match="outside"):
        DStarLite(grid, (0, 1), (1, 1)).move_start((-1, 0))


# --- incremental replanning -----------------------------------------------------


@pytest.mark.parametrize("connectivity", [Connectivity.FOUR, Connectivity.EIGHT])
@pytest.mark.parametrize("seed", range(25))
def test_replanning_matches_fresh_search(seed, connectivity):
    """After robot moves and random obstacles appearing/disappearing, the repaired
    plan must equal a brand-new optimal search on the updated map."""
    rng = np.random.default_rng(seed)
    grid = random_test_grid(seed, shape=(20, 20), density=0.2)
    start, goal = corner_endpoints(grid)
    planner = DStarLite(grid, start, goal, connectivity=connectivity)
    occupied = grid.occupied.copy()
    result = planner.plan()
    for _ in range(4):
        if result.success and len(result.path) > 3:
            start = result.path[2]
            planner.move_start(start)
        cells = {tuple(int(v) for v in rng.integers(0, 20, size=2)) for _ in range(8)}
        changes = {c: bool(rng.random() < 0.6) for c in cells if c not in (start, goal)}
        for cell, value in changes.items():
            occupied[cell] = value
        planner.update_cells(changes)
        result = planner.plan()
        assert_matches_dijkstra(result, OccupancyGrid(occupied), start, goal, connectivity)


def test_no_changes_means_no_work():
    grid = random_test_grid(2, shape=(20, 20), density=0.15)
    start, goal = corner_endpoints(grid)
    planner = DStarLite(grid, start, goal)
    assert planner.plan().nodes_expanded > 0
    again = planner.plan()
    assert again.nodes_expanded == 0
    assert again.success


def test_unblocking_a_wall_finds_a_path():
    grid = grid_from_rows(["..#..", "..#..", "..#.."])
    planner = DStarLite(grid, (1, 0), (1, 4))
    assert planner.plan().status is SearchStatus.NO_PATH
    planner.update_cells({(1, 2): False})
    result = planner.plan()
    assert result.success
    assert result.cost == pytest.approx(4.0)


def test_update_cells_is_applied_to_own_copy():
    grid = OccupancyGrid.empty(4, 4)
    planner = DStarLite(grid, (0, 0), (3, 3))
    planner.update_cells({(1, 1): True, (2, 2): False})  # second is a no-op
    assert planner.grid.occupied[1, 1]
    assert not grid.occupied[1, 1]  # caller's grid untouched


def test_new_obstacle_reroutes():
    grid = OccupancyGrid.empty(5, 7)
    planner = DStarLite(grid, (2, 0), (2, 6))
    assert planner.plan().cost == pytest.approx(6.0)
    planner.update_cells({(r, 3): True for r in range(1, 5)})  # wall with a gap at row 0
    result = planner.plan()
    assert (0, 3) in result.path
    assert_matches_dijkstra(result, planner.grid, (2, 0), (2, 6), Connectivity.EIGHT)


# --- navigation simulation ------------------------------------------------------


@pytest.mark.parametrize("planner", ["dstar", "astar"])
@pytest.mark.parametrize("name", ["open_field", "maze", "trap"])
def test_navigation_reaches_goal_safely(name, planner):
    grid_map = load_ascii(f"{MAPS}/{name}.txt")
    nav = navigate(grid_map.grid, grid_map.start, grid_map.goal, planner=planner)
    assert nav.reached_goal
    assert nav.trajectory[0] == grid_map.start
    assert nav.trajectory[-1] == grid_map.goal
    # Every step is a legal move on the *real* map: the robot never hits anything.
    assert_valid_path(
        grid_map.grid, nav.trajectory, grid_map.start, grid_map.goal, Connectivity.EIGHT
    )
    assert nav.distance == pytest.approx(path_cost(nav.trajectory))
    # It only knows about real obstacles.
    assert not np.any(nav.known.occupied & ~grid_map.grid.occupied)


@pytest.mark.parametrize("name", ["maze", "trap"])
def test_dstar_lite_expands_fewer_nodes_than_astar_replanning(name):
    # Deterministic regression on the sample maps (D* Lite reuses its search).
    grid_map = load_ascii(f"{MAPS}/{name}.txt")
    dstar = navigate(grid_map.grid, grid_map.start, grid_map.goal, planner="dstar")
    astar = navigate(grid_map.grid, grid_map.start, grid_map.goal, planner="astar")
    assert dstar.total_expanded < astar.total_expanded


def test_navigation_without_any_route():
    grid = grid_from_rows(["..#..", "..#..", "..#.."])
    nav = navigate(grid, (1, 0), (1, 4), sensor_range=5)
    assert not nav.reached_goal
    assert nav.known.occupied[:, 2].all()  # it found the whole wall before giving up


def test_known_map_and_sensor_range():
    grid = grid_from_rows(["........", "....#...", "........"])
    known = OccupancyGrid(grid.occupied)  # already knows everything
    nav = navigate(grid, (1, 0), (1, 7), known=known)
    assert nav.replans == 0  # nothing new to discover
    nav = navigate(grid, (0, 0), (0, 7), sensor_range=0.5)  # sees only its own cell
    assert nav.reached_goal


def test_navigate_rejects_unknown_planner():
    with pytest.raises(ValueError, match="planner"):
        navigate(OccupancyGrid.empty(3, 3), (0, 0), (2, 2), planner="rrt")


def test_readme_scenario_regression():
    # Found by running the README example: on an open map, sqrt(2) rounding noise in
    # the keys left route cells unsettled and path extraction failed.
    planner = DStarLite(OccupancyGrid.empty(30, 50), (1, 1), (28, 48))
    result = planner.plan()
    planner.move_start(result.path[1])
    planner.update_cells({(4, 7): True})
    result = planner.plan()
    assert result.success
    assert_valid_path(
        OccupancyGrid(planner.grid.occupied),
        result.path,
        result.path[0],
        (28, 48),
        Connectivity.EIGHT,
    )


@pytest.mark.parametrize("seed", range(80))
def test_replanning_stress_on_open_maps(seed):
    """Larger, emptier maps than above: long sqrt(2) sums are where float noise bites.
    Without rounded keys, several of these seeds failed (crash or wrong cost)."""
    rng = np.random.default_rng(seed)
    shape = (int(rng.integers(10, 40)), int(rng.integers(10, 60)))
    occupied = rng.random(shape) < float(rng.choice([0.0, 0.05, 0.15]))
    start, goal = (0, 0), (shape[0] - 1, shape[1] - 1)
    occupied[start] = occupied[goal] = False
    connectivity = Connectivity.EIGHT if seed % 2 else Connectivity.FOUR
    planner = DStarLite(OccupancyGrid(occupied), start, goal, connectivity=connectivity)
    result = planner.plan()
    for _ in range(5):
        if result.success and len(result.path) > 2:
            start = result.path[int(rng.integers(1, min(4, len(result.path))))]
            planner.move_start(start)
        changes = {}
        for _ in range(int(rng.integers(1, 6))):
            cell = (int(rng.integers(0, shape[0])), int(rng.integers(0, shape[1])))
            if cell not in (start, goal):
                changes[cell] = bool(rng.random() < 0.7)
        for cell, value in changes.items():
            occupied[cell] = value
        planner.update_cells(changes)
        result = planner.plan()
        assert_matches_dijkstra(result, OccupancyGrid(occupied), start, goal, connectivity)


# --- input validation ---------------------------------------------------------


def test_update_cells_rejects_a_negative_cell():
    planner = DStarLite(OccupancyGrid.empty(5, 5), (0, 0), (4, 4))
    with pytest.raises(ValueError, match="outside"):
        planner.update_cells({(-1, 0): True})
    assert not planner.grid.occupied[4, 0]  # numpy would have wrapped here


def test_rejects_3d_connectivity():
    with pytest.raises(ValueError, match="3D"):
        DStarLite(OccupancyGrid.empty(3, 3), (0, 0), (2, 2), connectivity=Connectivity.SIX)


def test_float_start_cell_rejected():
    with pytest.raises(ValueError, match="integers"):
        DStarLite(OccupancyGrid.empty(5, 5), (0.5, 0.5), (4, 4))  # type: ignore[arg-type]


def test_navigate_rejects_a_known_map_of_another_shape():
    with pytest.raises(ValueError, match="shape"):
        navigate(OccupancyGrid.empty(5, 5), (0, 0), (4, 4), known=OccupancyGrid.empty(8, 8))


@pytest.mark.parametrize("sensor_range", [-1.0, float("nan")])
def test_navigate_rejects_a_bad_sensor_range(sensor_range):
    with pytest.raises(ValueError, match="sensor_range"):
        navigate(OccupancyGrid.empty(4, 4), (0, 0), (3, 3), sensor_range=sensor_range)
