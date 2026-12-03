import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: must happen before pyplot is imported

import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from conftest import grid_from_rows  # noqa: E402
from gridplan.grid import OccupancyGrid  # noqa: E402
from gridplan.inflation import inflate  # noqa: E402
from gridplan.search import astar  # noqa: E402
from gridplan.smoothing import smooth_path  # noqa: E402
from gridplan.viz import (  # noqa: E402
    COLORS,
    animate_search,
    plot_result,
    render_layers,
    summarize,
    trace_frames,
)

REPO = Path(__file__).resolve().parents[1]
GRID = grid_from_rows(
    [
        "......",
        "..##..",
        "..#...",
        "......",
    ]
)
START, GOAL = (0, 0), (3, 5)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def rgb(name):
    return pytest.approx(mcolors.to_rgb(COLORS[name]))


# --- render_layers ------------------------------------------------------------


def test_render_layers_colors_each_layer():
    image = render_layers(GRID, explored=[(0, 0)], open_set=[(0, 1)])
    assert image.shape == (4, 6, 3)
    assert tuple(image[1, 2]) == rgb("obstacle")
    assert tuple(image[0, 0]) == rgb("explored")
    assert tuple(image[0, 1]) == rgb("open")
    assert tuple(image[3, 5]) == rgb("free")


def test_render_layers_paints_inflation_zone():
    inflated = inflate(GRID, 1.0)
    image = render_layers(GRID, inflated=inflated)
    assert tuple(image[1, 2]) == rgb("obstacle")  # real obstacle stays dark
    assert tuple(image[0, 2]) == rgb("inflation")  # blocked only by the radius
    assert tuple(image[3, 5]) == rgb("free")


def test_render_layers_rejects_mismatched_inflated_grid():
    with pytest.raises(ValueError, match="shape"):
        render_layers(GRID, inflated=OccupancyGrid.empty(2, 2))


# --- plot_result --------------------------------------------------------------


def test_plot_result_draws_path_and_legend():
    result = astar(GRID, START, GOAL, record_trace=True)
    ax = plot_result(GRID, result, START, GOAL)
    path_line = ax.lines[0]
    rows, cols = zip(*result.path, strict=True)
    assert list(path_line.get_xdata()) == list(cols)  # x is the column
    assert list(path_line.get_ydata()) == list(rows)  # y is the row
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels == ["obstacle", "explored", "open set", "path", "start", "goal"]
    assert ax.get_title(loc="left").startswith("cost ")


def test_plot_result_with_inflation_adds_legend_entry():
    inflated = inflate(GRID, 0.6)
    result = astar(inflated, START, GOAL, record_trace=True)
    ax = plot_result(GRID, result, START, GOAL, inflated=inflated)
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels[:2] == ["obstacle", "inflation"]


def test_plot_result_with_smoothed_path():
    grid = OccupancyGrid.empty(6, 8)
    result = astar(grid, (0, 0), (5, 7), record_trace=True)
    smoothed = smooth_path(grid, result.path)
    ax = plot_result(grid, result, (0, 0), (5, 7), smoothed=smoothed)
    grid_line, smooth_line = ax.lines[:2]
    assert grid_line.get_linestyle() == "--"  # grid path drawn dashed underneath
    assert list(smooth_line.get_xdata()) == [c for _, c in smoothed]
    assert list(smooth_line.get_ydata()) == [r for r, _ in smoothed]
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert "grid path" in labels and "smoothed" in labels and "path" not in labels
    assert "smoothed 8.60" in ax.get_title(loc="left")  # hypot(5, 7) = 8.602


def test_animation_reveals_smoothed_path(tmp_path):
    result = astar(GRID, START, GOAL, record_trace=True)
    smoothed = smooth_path(GRID, result.path)
    anim = animate_search(GRID, result, START, GOAL, smoothed=smoothed, hold_frames=1)
    path_lines = plt.gcf().axes[0].lines[:2]
    assert not any(line.get_visible() for line in path_lines)
    anim.save(tmp_path / "s.gif", writer="pillow", fps=10)
    assert all(line.get_visible() for line in path_lines)


def test_plot_result_without_trace_omits_search_layers():
    result = astar(GRID, START, GOAL)
    ax = plot_result(GRID, result, START, GOAL, title="custom")
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert "explored" not in labels
    assert ax.get_title(loc="left") == "custom"


def test_plot_result_for_failed_search():
    grid = grid_from_rows([".#."])
    result = astar(grid, (0, 0), (0, 2), record_trace=True)
    ax = plot_result(grid, result, (0, 0), (0, 2))
    assert len(ax.lines) == 2  # only the start and goal markers, no path
    assert ax.get_title(loc="left").startswith("no_path")


def test_summarize():
    result = astar(OccupancyGrid.empty(1, 3), (0, 0), (0, 2))
    assert summarize(result).startswith("cost 2.00 · 3 expanded")


# --- animation ----------------------------------------------------------------


def test_trace_frames_end_in_final_state():
    result = astar(GRID, START, GOAL, record_trace=True)
    frames = list(trace_frames(result.trace))
    assert frames[0].step == 0
    assert frames[0].open_set == {START}
    assert frames[-1].step == result.nodes_expanded
    assert frames[-1].explored == set(result.trace.expanded)
    assert frames[-1].open_set == result.trace.open_set_after(result.nodes_expanded)


def test_trace_frames_subsamples_long_searches():
    grid = OccupancyGrid.empty(40, 40)
    result = astar(grid, (0, 0), (39, 39), heuristic=lambda a, b: 0.0, record_trace=True)
    assert result.nodes_expanded > 1000
    frames = list(trace_frames(result.trace, max_frames=50))
    assert len(frames) <= 51  # 50 + the initial frame
    assert frames[-1].step == result.nodes_expanded


def test_animation_frames_and_final_path(tmp_path):
    result = astar(GRID, START, GOAL, record_trace=True)
    anim = animate_search(GRID, result, START, GOAL, hold_frames=5)
    expected = len(list(trace_frames(result.trace))) + 5
    assert len(list(anim.new_saved_frame_seq())) == expected

    path_line = plt.gcf().axes[0].lines[0]
    assert not path_line.get_visible()  # hidden while the search runs
    gif = tmp_path / "search.gif"
    anim.save(gif, writer="pillow", fps=10)  # renders every frame
    assert gif.stat().st_size > 0
    assert path_line.get_visible()  # revealed on the final frame


def test_animate_search_requires_trace():
    result = astar(GRID, START, GOAL)
    with pytest.raises(ValueError, match="record_trace"):
        animate_search(GRID, result, START, GOAL)


# --- demo script --------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize(
    "args",
    [
        ["--map", "maps/maze.txt", "--save", "{tmp}/maze.png"],
        ["--map", "maps/warehouse.png", "--conn", "4", "--save", "{tmp}/wh.png"],
        [
            "--random",
            "12x16",
            "--seed",
            "1",
            "--animate",
            "--max-frames",
            "20",
            "--save",
            "{tmp}/r.gif",
        ],
        [
            "--map",
            "maps/warehouse.png",
            "--resolution",
            "0.1",
            "--robot-radius",
            "0.25",
            "--save",
            "{tmp}/inflated.png",
        ],
        ["--map", "maps/open_field.txt", "--smooth", "--save", "{tmp}/smooth.png"],
        [
            "--random",
            "12x16",
            "--seed",
            "1",
            "--smooth",
            "--animate",
            "--max-frames",
            "20",
            "--save",
            "{tmp}/smooth.gif",
        ],
    ],
    ids=["ascii", "png", "random-gif", "inflated", "smooth", "smooth-gif"],
)
def test_demo_script_runs(tmp_path, args):
    args = [a.format(tmp=tmp_path) for a in args]
    completed = subprocess.run(
        [sys.executable, "scripts/demo.py", *args, "--no-show"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert "status         success" in completed.stdout
    saved = Path(args[args.index("--save") + 1])
    assert saved.stat().st_size > 0


@pytest.mark.slow
def test_demo_reports_robot_too_large():
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/demo.py",
            "--map",
            "maps/warehouse.png",
            "--resolution",
            "0.1",
            "--robot-radius",
            "0.45",
            "--no-show",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 2
    assert "robot is too large" in completed.stderr


def test_plot_navigation():
    from gridplan.dstar_lite import navigate
    from gridplan.viz import plot_navigation

    grid = grid_from_rows(["......", "..##..", "......"])
    nav = navigate(grid, (1, 0), (1, 5), sensor_range=1.5)
    ax = plot_navigation(grid, nav, (1, 0), (1, 5))
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels == ["seen obstacle", "unseen obstacle", "trajectory", "start", "goal"]
    assert ax.get_title(loc="left").startswith("reached goal")
    assert list(ax.lines[0].get_xdata()) == [c for _, c in nav.trajectory]


@pytest.mark.slow
def test_replan_demo_script_runs(tmp_path):
    out = tmp_path / "nav.png"
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/replan_demo.py",
            "--map",
            "maps/trap.txt",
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
    assert "fewer nodes than replanning with A*" in completed.stdout
    assert out.stat().st_size > 0


@pytest.mark.slow
def test_demo_runs_theta_star():
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/demo.py",
            "--map",
            "maps/open_field.txt",
            "--algo",
            "theta",
            "--no-show",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert "path cost      56.605" in completed.stdout


def test_cost_shading_and_legend():
    import numpy as np

    from gridplan.inflation import proximity_costs

    costs = proximity_costs(GRID, radius=2.0)
    costed = GRID.with_costs(costs, weight=2.0)
    image = render_layers(costed)
    assert tuple(image[1, 2]) == rgb("obstacle")
    # Free cells darken from white towards COLORS["cost"] in proportion to their cost
    # (a cell beside an obstacle is 0.5 cells from its edge: cost exp(-3*0.5/2) = 0.47).
    darkest = mcolors.to_rgb(COLORS["cost"])[0]
    expected = 1.0 - (1.0 - darkest) * costs[0, 2]
    assert tuple(image[0, 2]) == pytest.approx((expected,) * 3)
    far = np.unravel_index(np.argmin(np.where(GRID.occupied, 2, costs)), costs.shape)
    assert image[far].mean() > image[0, 2].mean()  # lower cost, lighter
    result = astar(costed, START, GOAL, record_trace=True)
    ax = plot_result(costed, result, START, GOAL)
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert "high cost" in labels


@pytest.mark.slow
def test_demo_cost_weight_reports_clearance():
    args = [
        "--map",
        "maps/warehouse.png",
        "--resolution",
        "0.1",
        "--start",
        "5,5",
        "--goal",
        "54,84",
        "--smooth",
        "--no-show",
    ]
    runs = {}
    for weight in ("0", "3"):
        completed = subprocess.run(
            [sys.executable, "scripts/demo.py", *args, "--cost-weight", weight],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert completed.returncode == 0, completed.stderr
        line = next(x for x in completed.stdout.splitlines() if x.startswith("clearance"))
        runs[weight] = float(line.split("mean ")[1].split(" ")[0])
    assert runs["3"] > runs["0"] + 0.1


def test_animated_cost_aware_search_keeps_the_cost_legend(tmp_path):
    from gridplan.inflation import proximity_costs

    costs = proximity_costs(GRID, radius=2.0)
    costed = GRID.with_costs(costs, weight=2.0)
    result = astar(costed, START, GOAL, record_trace=True)
    _, ax = plt.subplots()
    anim = animate_search(costed, result, START, GOAL, ax=ax, hold_frames=1)
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert "high cost" in labels
    anim.save(tmp_path / "costs.gif", writer="pillow", fps=10)  # render, so teardown is quiet
