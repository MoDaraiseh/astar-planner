"""Edge cases of the public API that the feature tests don't reach."""

import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from gridplan.dstar_lite import DStarLite, navigate  # noqa: E402
from gridplan.grid import OccupancyGrid  # noqa: E402
from gridplan.grid3d import VoxelGrid, random_voxel_grid  # noqa: E402
from gridplan.inflation import inflation_footprint, obstacle_distance, proximity_costs  # noqa: E402
from gridplan.maps import corner_endpoints  # noqa: E402
from gridplan.search import ALGORITHMS, astar, plan  # noqa: E402
from gridplan.smoothing import line_of_sight, path_cells  # noqa: E402
from gridplan.viz import plot_result_3d, trace_frames  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_plan_dispatches_every_algorithm(algorithm):
    grid = OccupancyGrid.empty(5, 5)
    result = plan(algorithm, grid, (0, 0), (4, 4))
    assert result.success
    assert result.path[0] == (0, 0) and result.path[-1] == (4, 4)


def test_plan_rejects_unknown_algorithm_and_runs_theta_in_3d():
    with pytest.raises(ValueError, match="unknown algorithm"):
        plan("rrt", OccupancyGrid.empty(2, 2), (0, 0), (1, 1))
    result = plan("theta", VoxelGrid.empty(3, 3, 3), (0, 0, 0), (2, 2, 2))
    assert result.path == [(0, 0, 0), (2, 2, 2)]  # one straight segment


@pytest.mark.parametrize("cell", [(-1, 0), (0, -1), (3, 0), (0, 3)])
def test_dstar_move_start_out_of_bounds(cell):
    planner = DStarLite(OccupancyGrid.empty(3, 3), (0, 0), (2, 2))
    with pytest.raises(ValueError, match="outside"):
        planner.move_start(cell)


def test_input_validation():
    grid = OccupancyGrid.empty(3, 3)
    with pytest.raises(ValueError, match="radius_cells"):
        inflation_footprint(-1.0)
    with pytest.raises(ValueError, match="max_distance"):
        obstacle_distance(grid, -1.0)
    with pytest.raises(ValueError, match="decay"):
        proximity_costs(grid, 1.0, decay=-1.0)
    with pytest.raises(ValueError, match="no free cells"):
        corner_endpoints(OccupancyGrid(np.ones((2, 2), dtype=bool)))
    with pytest.raises(ValueError, match="outside"):
        line_of_sight(VoxelGrid.empty(2, 2, 2), (0, 0, 0), (2, 2, 2))
    with pytest.raises(ValueError, match="2D robot"):
        navigate(VoxelGrid.empty(2, 2, 2), (0, 0, 0), (1, 1, 1))
    with pytest.raises(ValueError, match="max_frames"):
        list(trace_frames(astar(grid, (0, 0), (2, 2), record_trace=True).trace, max_frames=0))
    assert path_cells([]) == []


def test_plot_result_3d():
    start, goal = (0, 0, 0), (3, 5, 5)
    grid = random_voxel_grid((4, 6, 6), 0.15, seed=2, keep_free=[start, goal])
    result = astar(grid, start, goal)
    ax = plot_result_3d(grid, result, start, goal)
    assert ax.get_zlabel() == "layer"
    path_line = ax.lines[0]
    xs, ys, zs = path_line.get_data_3d()
    assert list(zs) == [layer + 0.5 for layer, _, _ in result.path]  # z is the layer
    assert list(xs) == [col + 0.5 for _, _, col in result.path]  # x is the column
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels == ["obstacle", "path", "start", "goal"]


@pytest.mark.slow
def test_demo3d_script_runs(tmp_path):
    out = tmp_path / "voxels.png"
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/demo3d.py",
            "--shape",
            "4x8x8",
            "--conn",
            "18",
            "--save",
            str(out),
            "--no-show",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert "connectivity 18" in completed.stdout
    assert out.stat().st_size > 0
