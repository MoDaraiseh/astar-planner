"""Matplotlib visualization of searches: a static plot and a step-by-step animation.

Layers, bottom to top: free space (white), obstacles, explored (closed) cells,
the open set (frontier), the final path, then start and goal markers.

Colors come from a palette checked with a color-vision-deficiency validator.
Yellow and aqua are below 3:1 contrast on white, so every layer also has a
legend label, and start and goal use different marker shapes.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from matplotlib import colors as mcolors
from matplotlib.animation import FuncAnimation
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from numpy.typing import NDArray

from gridplan.dstar_lite import NavigationResult
from gridplan.grid import Cell, OccupancyGrid
from gridplan.grid3d import Cell3D, VoxelGrid
from gridplan.search import SearchResult, SearchTrace, path_cost

if TYPE_CHECKING:
    from mpl_toolkits.mplot3d.axes3d import Axes3D

COLORS: dict[str, str] = {
    "free": "#ffffff",
    "obstacle": "#2b2b2b",
    "inflation": "#a3a3a3",  # mid gray: blocked only by the robot's radius
    "unseen": "#d9d9d9",  # light gray: real obstacles the robot never sensed
    "cost": "#c6c6c6",  # free cells shade from white towards this as their cost -> 1
    "explored": "#cce3fd",  # light blue: recedes, reads as "already covered"
    "open": "#f2a600",  # yellow: the frontier
    "path": "#1757ac",  # dark blue: the answer, strongest mark
    "start": "#00b894",  # aqua circle
    "goal": "#ec4647",  # red star
    "text": "#191919",
}


@dataclass(frozen=True)
class Frame:
    """Search state after ``step`` expansions, for one animation frame."""

    step: int
    explored: frozenset[Cell]
    open_set: frozenset[Cell]


# --- rendering ----------------------------------------------------------------


def render_layers(
    grid: OccupancyGrid,
    explored: Collection[Cell] = (),
    open_set: Collection[Cell] = (),
    inflated: OccupancyGrid | None = None,
) -> NDArray[np.floating]:
    """Paint the cell layers into an RGB image of shape ``(rows, cols, 3)``.

    If ``inflated`` is given, cells it blocks that ``grid`` does not are painted
    as the inflation zone.
    """
    image = np.empty((*grid.shape, 3))
    image[:] = mcolors.to_rgb(COLORS["free"])
    if inflated is not None:
        _check_same_shape(grid, inflated)
        image[inflated.occupied & ~grid.occupied] = mcolors.to_rgb(COLORS["inflation"])
    image[grid.occupied] = mcolors.to_rgb(COLORS["obstacle"])
    _paint(image, explored, COLORS["explored"])
    _paint(image, open_set, COLORS["open"])
    if grid.costs is not None:
        # Darken free cells by their cost *after* the other layers, so the cost
        # field stays visible under explored and open cells. A cost of 1 turns
        # white into COLORS["cost"]; other colours darken by the same factor.
        darkest = mcolors.to_rgb(COLORS["cost"])[0]  # gray: equal channels
        shade = 1.0 - (1.0 - darkest) * grid.costs
        free = ~grid.occupied if inflated is None else ~inflated.occupied
        image[free] *= shade[free][:, None]
    return image


def _paint(image: NDArray[np.floating], cells: Collection[Cell], color: str) -> None:
    """Set every cell in ``cells`` to ``color``."""
    if cells:
        rows, cols = zip(*cells, strict=True)
        image[list(rows), list(cols)] = mcolors.to_rgb(color)


def _check_same_shape(grid: OccupancyGrid, inflated: OccupancyGrid) -> None:
    if inflated.shape != grid.shape:
        raise ValueError(f"inflated grid shape {inflated.shape} != grid shape {grid.shape}")


def plot_result(
    grid: OccupancyGrid,
    result: SearchResult[Cell],
    start: Cell,
    goal: Cell,
    *,
    inflated: OccupancyGrid | None = None,
    smoothed: Sequence[Cell] | None = None,
    ax: Axes | None = None,
    title: str | None = None,
) -> Axes:
    """Draw a finished search: obstacles, explored cells, open set, path and endpoints.

    Explored and open cells are only drawn if ``result`` has a trace
    (``record_trace=True``); otherwise just the map and path are shown.

    Args:
        grid: The original map (real obstacles).
        result: The planner's result.
        start: Start cell, marked with a circle.
        goal: Goal cell, marked with a star.
        inflated: The inflated map the planner actually searched, if any; the
            extra blocked cells are drawn as the inflation zone.
        smoothed: Smoothed waypoints (see :func:`gridplan.smoothing.smooth_path`).
            If given, they are drawn as the main path and the grid path is
            shown dashed underneath.
        ax: Axes to draw on; a new figure is created if omitted.
        title: Plot title; defaults to a summary of the result.

    Returns:
        The axes drawn on.
    """
    ax = ax if ax is not None else _new_axes(grid)
    explored, open_set = _final_sets(result.trace)
    image = render_layers(grid, explored, open_set, inflated)
    ax.imshow(image, origin="upper", interpolation="nearest")
    _draw_paths(ax, result.path, smoothed)
    _draw_endpoints(ax, start, goal)
    _style_axes(ax, title if title is not None else summarize(result, smoothed))
    _add_legend(
        ax,
        with_search_layers=result.trace is not None,
        with_inflation=inflated is not None,
        with_smoothed=bool(smoothed),
        with_costs=grid.costs is not None,
    )
    return ax


def summarize(result: SearchResult[Any], smoothed: Sequence[Cell] | None = None) -> str:
    """One-line description of a result, e.g. for a plot title."""
    runtime_ms = result.runtime_s * 1e3
    if not result.success:
        return f"{result.status.value} · {result.nodes_expanded} expanded · {runtime_ms:.1f} ms"
    text = f"cost {result.cost:.2f} · {result.nodes_expanded} expanded · {runtime_ms:.1f} ms"
    if smoothed:
        text += f" · smoothed {path_cost(smoothed):.2f}"
    return text


def _final_sets(trace: SearchTrace[Cell] | None) -> tuple[set[Cell], set[Cell]]:
    if trace is None:
        return set(), set()
    return set(trace.expanded), trace.open_set_after(len(trace.expanded))


def _new_axes(grid: OccupancyGrid) -> Axes:
    import matplotlib.pyplot as plt  # imported lazily so the library never picks a backend

    rows, cols = grid.shape
    scale = 9.0 / max(rows, cols)
    _, ax = plt.subplots(figsize=(max(cols * scale, 4.0), max(rows * scale, 3.0) + 0.8))
    return ax


_GRID_PATH_DASHED: dict[str, Any] = {"linewidth": 1.5, "linestyle": (0, (3, 2))}
_SMOOTHED_PATH: dict[str, Any] = {"linewidth": 2.5, "marker": "o", "markersize": 4}


def _draw_paths(
    ax: Axes, grid_path: Sequence[Cell], smoothed: Sequence[Cell] | None = None
) -> list[Line2D]:
    """Draw the grid path, plus the smoothed path if given; return the lines drawn.

    Without smoothing the grid path is the main (thick, solid) line. With
    smoothing the grid path becomes thin and dashed, so the two are told apart
    by line style rather than by another color.
    """
    if not grid_path:
        return []
    if not smoothed:
        return [_plot_cells(ax, grid_path, linewidth=2.5, solid_capstyle="round")]
    return [
        _plot_cells(ax, grid_path, **_GRID_PATH_DASHED),
        _plot_cells(ax, smoothed, solid_capstyle="round", **_SMOOTHED_PATH),
    ]


def _plot_cells(ax: Axes, cells: Sequence[Cell], **style: Any) -> Line2D:
    rows, cols = zip(*cells, strict=True)
    # Plot x = column, y = row: imshow puts cell (r, c) at pixel centre (c, r).
    (line,) = ax.plot(cols, rows, color=COLORS["path"], **style)
    return line


def _draw_endpoints(ax: Axes, start: Cell, goal: Cell) -> None:
    ring: dict[str, Any] = {
        "markeredgecolor": "white",
        "markeredgewidth": 1.5,
        "linestyle": "none",
        "zorder": 5,
    }
    ax.plot(start[1], start[0], marker="o", markersize=10, color=COLORS["start"], **ring)
    ax.plot(goal[1], goal[0], marker="*", markersize=16, color=COLORS["goal"], **ring)


def _style_axes(ax: Axes, title: str) -> None:
    ax.set_title(title, color=COLORS["text"], fontsize=11, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#c4c4c4")


def _add_legend(
    ax: Axes,
    *,
    with_search_layers: bool,
    with_inflation: bool = False,
    with_smoothed: bool = False,
    with_costs: bool = False,
) -> None:
    def square(name: str, label: str) -> Patch:
        return Patch(facecolor=COLORS[name], edgecolor="#c4c4c4", label=label)

    def marker(name: str, symbol: str, label: str, size: float) -> Line2D:
        return Line2D(
            [],
            [],
            marker=symbol,
            color=COLORS[name],
            markersize=size,
            linestyle="none",
            label=label,
        )

    handles: list[Patch | Line2D] = [square("obstacle", "obstacle")]
    if with_inflation:
        handles.append(square("inflation", "inflation"))
    if with_costs:
        handles.append(square("cost", "high cost"))
    if with_search_layers:
        handles += [square("explored", "explored"), square("open", "open set")]
    if with_smoothed:
        handles += [
            Line2D([], [], color=COLORS["path"], label="grid path", **_GRID_PATH_DASHED),
            Line2D([], [], color=COLORS["path"], label="smoothed", **_SMOOTHED_PATH),
        ]
    else:
        handles.append(Line2D([], [], color=COLORS["path"], linewidth=2.5, label="path"))
    handles += [
        marker("start", "o", "start", 8),
        marker("goal", "*", "goal", 12),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(handles),
        frameon=False,
        fontsize=9,
        handlelength=1.2,
        columnspacing=1.2,
    )


def plot_navigation(
    true_grid: OccupancyGrid,
    nav: NavigationResult,
    start: Cell,
    goal: Cell,
    *,
    ax: Axes | None = None,
    title: str | None = None,
) -> Axes:
    """Draw a :func:`gridplan.dstar_lite.navigate` run on the real map.

    Obstacles the robot discovered are dark, real obstacles it never sensed are
    light gray, and the line is the trajectory it actually drove.
    """
    ax = ax if ax is not None else _new_axes(true_grid)
    known = nav.known.occupied if nav.known is not None else true_grid.occupied
    image = np.empty((*true_grid.shape, 3))
    image[:] = mcolors.to_rgb(COLORS["free"])
    image[true_grid.occupied] = mcolors.to_rgb(COLORS["unseen"])
    image[true_grid.occupied & known] = mcolors.to_rgb(COLORS["obstacle"])
    ax.imshow(image, origin="upper", interpolation="nearest")
    if nav.trajectory:
        _plot_cells(ax, nav.trajectory, linewidth=2.5, solid_capstyle="round")
    _draw_endpoints(ax, start, goal)
    outcome = "reached goal" if nav.reached_goal else "did not reach goal"
    default_title = (
        f"{outcome} · driven {nav.distance:.2f} · {nav.replans} replans · "
        f"{nav.total_expanded} expanded"
    )
    _style_axes(ax, title if title is not None else default_title)
    handles = [
        Patch(facecolor=COLORS["obstacle"], edgecolor="#c4c4c4", label="seen obstacle"),
        Patch(facecolor=COLORS["unseen"], edgecolor="#c4c4c4", label="unseen obstacle"),
        Line2D([], [], color=COLORS["path"], linewidth=2.5, label="trajectory"),
        Line2D([], [], marker="o", color=COLORS["start"], markersize=8, ls="none", label="start"),
        Line2D([], [], marker="*", color=COLORS["goal"], markersize=12, ls="none", label="goal"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(handles),
        frameon=False,
        fontsize=9,
        handlelength=1.2,
        columnspacing=1.2,
    )
    return ax


def plot_result_3d(
    grid: VoxelGrid,
    result: SearchResult[Cell3D],
    start: Cell3D,
    goal: Cell3D,
    *,
    ax: Axes3D | None = None,
    title: str | None = None,
) -> Axes3D:
    """Draw a 3D search: translucent obstacle voxels, the path, start and goal.

    Axes: x = column, y = row, z = layer (up). Voxel ``(layer, row, col)`` spans
    ``[col, col+1] x [row, row+1] x [layer, layer+1]``, so the path runs through
    voxel centres at ``+0.5``.
    """
    if ax is None:
        import matplotlib.pyplot as plt  # lazy, as in _new_axes

        fig = plt.figure(figsize=(8, 6.5))
        # computed_zorder=False: draw in call order, so the path stays on top of the
        # voxels instead of being depth-sorted behind them.
        ax = cast("Axes3D", fig.add_subplot(projection="3d", computed_zorder=False))
    filled = grid.occupied.transpose(2, 1, 0)  # (layer, row, col) -> (x=col, y=row, z=layer)
    obstacle_rgba = (*mcolors.to_rgb(COLORS["obstacle"]), 0.10)
    ax.voxels(filled, facecolors=obstacle_rgba, edgecolor=(0, 0, 0, 0.05), zorder=1)
    if result.path:
        layers, rows, cols = (np.array(axis) + 0.5 for axis in zip(*result.path, strict=True))
        ax.plot(cols, rows, layers, color=COLORS["path"], linewidth=3, zorder=10)
    for cell, name, marker, size in ((start, "start", "o", 60), (goal, "goal", "*", 140)):
        layer, row, col = cell
        ax.scatter(
            [col + 0.5],
            [row + 0.5],
            [layer + 0.5],
            color=COLORS[name],
            marker=marker,
            s=size,
            edgecolors="white",
            depthshade=False,
            zorder=11,
        )
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    ax.set_zlabel("layer")
    ax.set_title(title if title is not None else summarize(result), loc="left", fontsize=11)
    handles = [
        Patch(facecolor=obstacle_rgba, edgecolor="#c4c4c4", label="obstacle"),
        Line2D([], [], color=COLORS["path"], linewidth=2.5, label="path"),
        Line2D([], [], marker="o", color=COLORS["start"], markersize=8, ls="none", label="start"),
        Line2D([], [], marker="*", color=COLORS["goal"], markersize=12, ls="none", label="goal"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=9)
    return ax


# --- animation ----------------------------------------------------------------


def trace_frames(trace: SearchTrace[Cell], max_frames: int = 150) -> Iterator[Frame]:
    """Yield the search state at evenly spaced steps, ending with the final state.

    Long searches are subsampled so an animation has at most ``max_frames``
    frames. The sets are built incrementally, so this is linear in the trace
    length rather than recomputing the open set for every frame.
    """
    if max_frames < 1:
        raise ValueError(f"max_frames must be >= 1, got {max_frames}")
    total = len(trace.expanded)
    stride = max(1, math.ceil(total / max_frames))
    explored: set[Cell] = set()
    discovered: set[Cell] = {trace.expanded[0]} if trace.expanded else set()

    yield Frame(0, frozenset(), frozenset(discovered))
    for step in range(1, total + 1):
        explored.add(trace.expanded[step - 1])
        discovered.update(trace.discovered[step - 1])
        if step % stride == 0 or step == total:
            yield Frame(step, frozenset(explored), frozenset(discovered - explored))


def animate_search(
    grid: OccupancyGrid,
    result: SearchResult[Cell],
    start: Cell,
    goal: Cell,
    *,
    interval_ms: int = 60,
    max_frames: int = 150,
    hold_frames: int = 25,
    inflated: OccupancyGrid | None = None,
    smoothed: Sequence[Cell] | None = None,
    ax: Axes | None = None,
) -> FuncAnimation:
    """Animate the search step by step, then show the path.

    Save with ``anim.save("search.gif", writer="pillow")`` or show with ``plt.show()``.

    Args:
        grid: The original map (real obstacles).
        result: A result recorded with ``record_trace=True``.
        start: Start cell.
        goal: Goal cell.
        interval_ms: Delay between frames.
        max_frames: Upper bound on search frames (long searches are subsampled).
        hold_frames: Extra frames that hold the final picture at the end.
        inflated: The inflated map the planner searched, if any (see :func:`plot_result`).
        smoothed: Smoothed waypoints, revealed with the path at the end (see :func:`plot_result`).
        ax: Axes to draw on; a new figure is created if omitted.

    Raises:
        ValueError: If ``result`` has no trace.
    """
    if result.trace is None:
        raise ValueError("animate_search needs a result planned with record_trace=True")
    frames = list(trace_frames(result.trace, max_frames))
    frames += [frames[-1]] * hold_frames

    ax = ax if ax is not None else _new_axes(grid)
    image = ax.imshow(
        render_layers(grid, inflated=inflated), origin="upper", interpolation="nearest"
    )
    path_lines = _draw_paths(ax, result.path, smoothed)
    for line in path_lines:
        line.set_visible(False)
    _draw_endpoints(ax, start, goal)
    _style_axes(ax, "")
    _add_legend(
        ax,
        with_search_layers=True,
        with_inflation=inflated is not None,
        with_smoothed=bool(smoothed),
        with_costs=grid.costs is not None,
    )
    total = len(result.trace.expanded)

    def update(index: int) -> list:
        frame = frames[index]
        image.set_data(render_layers(grid, frame.explored, frame.open_set, inflated))
        done = frame.step == total
        for line in path_lines:
            line.set_visible(done)
        ax.set_title(
            summarize(result, smoothed) if done else f"expanded {frame.step} / {total}",
            color=COLORS["text"],
            fontsize=11,
            loc="left",
        )
        return [image, *path_lines]

    figure = cast(Figure, ax.figure)
    return FuncAnimation(figure, update, frames=len(frames), interval=interval_ms, blit=False)
