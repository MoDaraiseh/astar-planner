"""Plan a path on a map and plot it, or animate the search.

Examples:
    python scripts/demo.py --map maps/maze.txt
    python scripts/demo.py --map maps/trap.txt --algo greedy --animate
    python scripts/demo.py --map maps/warehouse.png --conn 4 --save out/warehouse.png
    python scripts/demo.py --random 40x60 --density 0.25 --seed 3 --animate --save out/r.gif
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

from gridplan.grid import Cell, Connectivity, OccupancyGrid
from gridplan.heuristics import HEURISTICS, is_admissible
from gridplan.maps import corner_endpoints, load_ascii, load_png, random_grid
from gridplan.search import ALGORITHMS, SearchResult, plan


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
    parser.add_argument("--animate", action="store_true", help="animate the search")
    parser.add_argument("--save", type=Path, help="save to .png (plot) or .gif (animation)")
    parser.add_argument("--no-show", action="store_true", help="do not open a window")
    return parser


def load_map(args: argparse.Namespace) -> tuple[OccupancyGrid, Cell, Cell]:
    """Load or generate the map; endpoints come from flags, then the file, then corners."""
    file_start = file_goal = None
    if args.random is not None:
        grid = random_grid(args.random, args.density, args.seed)
        corners = corner_endpoints(grid)
        grid = random_grid(args.random, args.density, args.seed, keep_free=corners)
    elif args.map.suffix.lower() == ".png":
        grid = load_png(args.map)
    else:
        grid_map = load_ascii(args.map)
        grid, file_start, file_goal = grid_map.grid, grid_map.start, grid_map.goal
    default_start, default_goal = corner_endpoints(grid)
    start = args.start or file_start or default_start
    goal = args.goal or file_goal or default_goal
    return grid, start, goal


def report(args: argparse.Namespace, result: SearchResult) -> None:
    heuristic = args.heuristic or "default"
    print(f"algorithm      {args.algo}  (connectivity {args.conn}, heuristic {heuristic})")
    print(f"status         {result.status.value}")
    print(f"path cost      {result.cost:.3f}  ({len(result.path)} cells)")
    print(f"nodes expanded {result.nodes_expanded}")
    print(f"runtime        {result.runtime_s * 1e3:.2f} ms")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from gridplan.viz import animate_search, plot_result

    connectivity = Connectivity(args.conn)
    if args.heuristic and not is_admissible(args.heuristic, connectivity):
        print(
            f"warning: {args.heuristic} is not admissible with {args.conn}-connectivity; "
            "the path may not be optimal",
            file=sys.stderr,
        )

    grid, start, goal = load_map(args)
    heuristic = HEURISTICS[args.heuristic] if args.heuristic else None
    result = plan(
        args.algo,
        grid,
        start,
        goal,
        heuristic=heuristic,
        connectivity=connectivity,
        weight=args.weight,
        record_trace=True,
    )
    report(args, result)

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
    if args.animate:
        anim = animate_search(grid, result, start, goal)
        if args.save is not None:
            anim.save(args.save, writer="pillow", fps=20)
            print(f"saved          {args.save}")
    else:
        ax = plot_result(grid, result, start, goal)
        if args.save is not None:
            ax.figure.savefig(args.save, dpi=120, bbox_inches="tight")
            print(f"saved          {args.save}")
    if not args.no_show:
        plt.show()
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
