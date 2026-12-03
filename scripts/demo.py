"""Plan a path on a map and plot it, or animate the search.

Examples:
    python scripts/demo.py --map maps/maze.txt
    python scripts/demo.py --map maps/trap.txt --algo greedy --animate
    python scripts/demo.py --map maps/warehouse.png --conn 4 --save out/warehouse.png
    python scripts/demo.py --random 40x60 --density 0.25 --seed 3 --animate --save out/r.gif
    python scripts/demo.py --map maps/warehouse.png --resolution 0.1 --robot-radius 0.25
    python scripts/demo.py --map maps/warehouse.png --resolution 0.1 --cost-weight 3 --smooth
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

from gridplan.grid import Cell, Connectivity, OccupancyGrid
from gridplan.heuristics import HEURISTICS, is_admissible
from gridplan.inflation import inflate, obstacle_distance, proximity_costs
from gridplan.maps import corner_endpoints, load_ascii, load_png, random_grid
from gridplan.search import ALGORITHMS, SearchResult, SearchStatus, path_cost, plan
from gridplan.smoothing import path_cells, smooth_path


def parse_cell(text: str) -> Cell:
    row, col = (int(part) for part in text.split(","))
    return row, col


def parse_shape(text: str) -> tuple[int, int]:
    rows, cols = (int(part) for part in text.lower().split("x"))
    return rows, cols


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--map", type=Path, help="ASCII (.txt) or image (.png) map")
    source.add_argument("--random", type=parse_shape, metavar="ROWSxCOLS", help="random map size")
    parser.add_argument("--density", type=float, default=0.25, help="random map obstacle density")
    parser.add_argument("--seed", type=int, default=0, help="random map seed")
    parser.add_argument("--start", type=parse_cell, metavar="ROW,COL")
    parser.add_argument("--goal", type=parse_cell, metavar="ROW,COL")
    parser.add_argument("--algo", choices=ALGORITHMS, default="astar")
    parser.add_argument("--heuristic", choices=sorted(HEURISTICS), default=None)
    parser.add_argument("--conn", type=int, choices=(4, 8), default=8, help="connectivity")
    parser.add_argument("--weight", type=float, default=1.0, help="A* heuristic weight")
    parser.add_argument("--resolution", type=float, default=1.0, help="metres per cell")
    parser.add_argument("--robot-radius", type=float, default=0.0, help="robot radius in metres")
    parser.add_argument(
        "--inflate-border", action="store_true", help="also keep the robot away from the map edge"
    )
    parser.add_argument(
        "--cost-weight",
        type=float,
        default=0.0,
        help="penalty for passing near obstacles (0 = off)",
    )
    parser.add_argument(
        "--cost-radius", type=float, default=0.6, help="metres within which obstacles add cost"
    )
    parser.add_argument("--smooth", action="store_true", help="smooth the path (any-angle)")
    parser.add_argument("--animate", action="store_true", help="animate the search")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=150,
        help="cap on animation frames (long searches are subsampled)",
    )
    parser.add_argument("--save", type=Path, help="save to .png (plot) or .gif (animation)")
    parser.add_argument("--no-show", action="store_true", help="do not open a window")
    return parser


def load_map(args: argparse.Namespace) -> tuple[OccupancyGrid, Cell | None, Cell | None]:
    """Load or generate the map, with any start/goal given by flags or the file.

    Raises:
        ValueError: If the map has no free cell (e.g. ``--random`` with
            ``--density 1.0``), so a full map is reported instead of a traceback.
    """
    file_start = file_goal = None
    if args.random is not None:
        grid = random_grid(args.random, args.density, args.seed)
        if grid.occupied.all():
            raise ValueError("the generated map has no free cells; lower --density")
        corners = corner_endpoints(grid)
        grid = random_grid(args.random, args.density, args.seed, keep_free=corners)
    elif args.map.suffix.lower() == ".png":
        grid = load_png(args.map)
    else:
        grid_map = load_ascii(args.map)
        grid, file_start, file_goal = grid_map.grid, grid_map.start, grid_map.goal
    grid = OccupancyGrid(grid.occupied, resolution=args.resolution, origin=grid.origin)
    return grid, args.start or file_start, args.goal or file_goal


def build_planning_grid(args: argparse.Namespace, grid: OccupancyGrid) -> OccupancyGrid | None:
    """The inflated grid, or None when the robot is a point (radius 0)."""
    if args.robot_radius <= 0:
        return None
    inflated = inflate(grid, args.robot_radius, border_is_obstacle=args.inflate_border)
    added = int(inflated.occupied.sum() - grid.occupied.sum())
    radius_cells = args.robot_radius / grid.resolution
    print(
        f"inflation      radius {args.robot_radius} m = {radius_cells:.2f} cells, "
        f"+{added} blocked cells"
    )
    return inflated


def report_clearance(grid: OccupancyGrid, path: list[Cell]) -> None:
    """Print how close the path comes to obstacles (measured up to 2 m)."""
    cap = 2.0
    distance = obstacle_distance(grid, cap)
    clearance = [min(float(distance[cell]), cap) for cell in path_cells(path)]
    mean = sum(clearance) / len(clearance)
    print(f"clearance      min {min(clearance):.2f}, mean {mean:.2f} (metres, capped at {cap})")


def report(args: argparse.Namespace, result: SearchResult) -> None:
    heuristic = args.heuristic or "default"
    print(f"algorithm      {args.algo}  (connectivity {args.conn}, heuristic {heuristic})")
    print(f"status         {result.status.value}")
    print(f"path cost      {result.cost:.3f}  ({len(result.path)} points)")
    print(f"nodes expanded {result.nodes_expanded}")
    print(f"runtime        {result.runtime_s * 1e3:.2f} ms")


def heuristic_warning(
    heuristic: str | None, algorithm: str, connectivity: Connectivity
) -> str | None:
    """The reason ``heuristic`` may return a longer path, or ``None`` if it is admissible."""
    if heuristic is None:
        return None
    if algorithm == "theta":
        if heuristic in ("manhattan", "octile"):
            return f"{heuristic} can overestimate an any-angle path; Theta* defaults to euclidean"
        return None
    if is_admissible(heuristic, connectivity):
        return None
    return f"{heuristic} is not admissible with {connectivity.value}-connectivity"


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not (math.isfinite(args.weight) and args.weight >= 0):
        parser.error(f"--weight must be finite and non-negative, got {args.weight}")
    if not (math.isfinite(args.robot_radius) and args.robot_radius >= 0):
        parser.error(f"--robot-radius must be finite and non-negative, got {args.robot_radius}")
    if not (math.isfinite(args.cost_weight) and args.cost_weight >= 0):
        parser.error(f"--cost-weight must be finite and non-negative, got {args.cost_weight}")
    if not (math.isfinite(args.resolution) and args.resolution > 0):
        parser.error(f"--resolution must be positive and finite, got {args.resolution}")
    if not 0.0 <= args.density <= 1.0:
        parser.error(f"--density must be in [0, 1], got {args.density}")
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from gridplan.viz import animate_search, plot_result

    connectivity = Connectivity(args.conn)
    warning = heuristic_warning(args.heuristic, args.algo, connectivity)
    if warning:
        print(f"warning: {warning}; the path may not be optimal", file=sys.stderr)

    try:
        grid, start, goal = load_map(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.cost_weight > 0:
        grid = grid.with_costs(proximity_costs(grid, args.cost_radius), args.cost_weight)
    inflated = build_planning_grid(args, grid)
    planning_grid = inflated if inflated is not None else grid
    if planning_grid.occupied.all():
        print("error: no free cells left; the robot is too large for this map", file=sys.stderr)
        return 2
    # Default endpoints are picked on the grid actually searched, so they are
    # never inside the inflation zone.
    default_start, default_goal = corner_endpoints(planning_grid)
    start, goal = start or default_start, goal or default_goal
    heuristic = HEURISTICS[args.heuristic] if args.heuristic else None
    result = plan(
        args.algo,
        planning_grid,
        start,
        goal,
        heuristic=heuristic,
        connectivity=connectivity,
        weight=args.weight,
        record_trace=True,
    )
    report(args, result)
    if grid.is_cost_aware:
        print(f"length         {path_cost(result.path):.3f}  (cost above includes the penalty)")
    if result.status in (SearchStatus.START_INVALID, SearchStatus.GOAL_INVALID):
        which = "start" if result.status is SearchStatus.START_INVALID else "goal"
        cell = start if which == "start" else goal
        zone = "an obstacle or its inflation zone" if inflated is not None else "an obstacle"
        print(f"hint           the {which} {cell} is inside {zone}")

    smoothed = None
    if args.smooth and result.success:
        # Smooth against the grid that was searched, so segments respect the inflation.
        smoothed = smooth_path(planning_grid, result.path)
        print(f"smoothed       {path_cost(smoothed):.3f}  ({len(smoothed)} waypoints)")
    if result.success:
        report_clearance(grid, smoothed or result.path)

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
    if args.animate and result.trace is not None and result.trace.expanded:
        anim = animate_search(
            grid,
            result,
            start,
            goal,
            inflated=inflated,
            smoothed=smoothed,
            max_frames=args.max_frames,
        )
        if args.save is not None:
            anim.save(args.save, writer="pillow", fps=20)
            print(f"saved          {args.save}")
    else:
        # An invalid endpoint has an empty trace, so it is plotted instead of animated.
        ax = plot_result(grid, result, start, goal, inflated=inflated, smoothed=smoothed)
        if args.save is not None:
            ax.figure.savefig(args.save, dpi=120, bbox_inches="tight")
            print(f"saved          {args.save}")
    if not args.no_show:
        plt.show()
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
