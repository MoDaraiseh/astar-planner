"""Drive a robot through a map it only discovers as it goes, replanning on the way.

The robot starts knowing nothing (every unknown cell is assumed free), senses
obstacles within --sensor-range cells, and replans whenever it sees something
new. The run is done twice, with D* Lite (incremental) and with A* from scratch,
and the planning effort is compared.

Examples:
    python scripts/replan_demo.py --map maps/trap.txt
    python scripts/replan_demo.py --map maps/maze.txt --sensor-range 2 --save out/maze_nav.png
    python scripts/replan_demo.py --random 80x120 --density 0.2 --seed 1
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import matplotlib

from gridplan.dstar_lite import navigate
from gridplan.grid import Cell, Connectivity, OccupancyGrid
from gridplan.maps import corner_endpoints, load_ascii, load_png, random_grid


def parse_shape(text: str) -> tuple[int, int]:
    try:
        rows, cols = (int(part) for part in text.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected ROWSxCOLS, got {text!r}") from exc
    if rows < 1 or cols < 1:
        raise argparse.ArgumentTypeError(f"rows and cols must be >= 1, got {text!r}")
    return rows, cols


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--map", type=Path, help="ASCII (.txt) or image (.png) map")
    source.add_argument("--random", type=parse_shape, metavar="ROWSxCOLS", help="random map size")
    parser.add_argument("--density", type=float, default=0.2, help="random map obstacle density")
    parser.add_argument("--seed", type=int, default=0, help="random map seed")
    parser.add_argument("--sensor-range", type=float, default=3.0, help="sensing radius in cells")
    parser.add_argument("--conn", type=int, choices=(4, 8), default=8, help="connectivity")
    parser.add_argument("--save", type=Path, help="save the D* Lite run as a .png")
    parser.add_argument("--no-show", action="store_true", help="do not open a window")
    return parser


def load(args: argparse.Namespace) -> tuple[OccupancyGrid, Cell, Cell]:
    if args.random is not None:
        corners = corner_endpoints(random_grid(args.random, args.density, args.seed))
        grid = random_grid(args.random, args.density, args.seed, keep_free=corners)
        return grid, *corners
    if args.map.suffix.lower() == ".png":
        grid = load_png(args.map)
        return grid, *corner_endpoints(grid)
    grid_map = load_ascii(args.map)
    default_start, default_goal = corner_endpoints(grid_map.grid)
    return grid_map.grid, grid_map.start or default_start, grid_map.goal or default_goal


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0.0 <= args.density <= 1.0:
        parser.error(f"--density must be in [0, 1], got {args.density}")
    if not (math.isfinite(args.sensor_range) and args.sensor_range >= 0):
        parser.error(f"--sensor-range must be finite and non-negative, got {args.sensor_range}")
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from gridplan.viz import plot_navigation

    try:
        grid, start, goal = load(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    connectivity = Connectivity(args.conn)
    runs = {}
    print(f"{'planner':<8} {'reached':>7} {'driven':>8} {'replans':>7} {'expanded':>9} {'ms':>7}")
    for planner in ("dstar", "astar"):
        t0 = time.perf_counter()
        nav = navigate(
            grid,
            start,
            goal,
            sensor_range=args.sensor_range,
            planner=planner,
            connectivity=connectivity,
        )
        ms = (time.perf_counter() - t0) * 1e3
        runs[planner] = nav
        print(
            f"{planner:<8} {str(nav.reached_goal):>7} {nav.distance:>8.2f} {nav.replans:>7} "
            f"{nav.total_expanded:>9} {ms:>7.0f}"
        )
    saving = 1 - runs["dstar"].total_expanded / max(runs["astar"].total_expanded, 1)
    print(f"\nD* Lite expanded {saving:.0%} fewer nodes than replanning with A* from scratch.")

    ax = plot_navigation(grid, runs["dstar"], start, goal)
    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        ax.figure.savefig(args.save, dpi=120, bbox_inches="tight")
        print(f"saved {args.save}")
    if not args.no_show:
        plt.show()
    return 0 if runs["dstar"].reached_goal else 1


if __name__ == "__main__":
    sys.exit(main())
