"""Plan through a random 3D voxel grid and plot it.

Examples:
    python scripts/demo3d.py
    python scripts/demo3d.py --shape 12x25x25 --density 0.25 --conn 6 --save out/voxels.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

from gridplan.grid import Connectivity
from gridplan.grid3d import random_voxel_grid
from gridplan.search import dijkstra, plan


def parse_shape(text: str) -> tuple[int, int, int]:
    try:
        layers, rows, cols = (int(part) for part in text.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected LAYERSxROWSxCOLS, got {text!r}") from exc
    if min(layers, rows, cols) < 1:
        raise argparse.ArgumentTypeError(f"every dimension must be >= 1, got {text!r}")
    return layers, rows, cols


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--shape", type=parse_shape, default=(8, 20, 20), metavar="LxRxC")
    parser.add_argument("--density", type=float, default=0.12, help="obstacle probability")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--conn", type=int, choices=(6, 18, 26), default=26, help="connectivity")
    parser.add_argument("--algo", choices=("astar", "dijkstra", "greedy"), default="astar")
    parser.add_argument("--save", type=Path, help="save the plot as .png")
    parser.add_argument("--no-show", action="store_true", help="do not open a window")
    args = parser.parse_args(argv)
    if not 0.0 <= args.density <= 1.0:
        parser.error(f"--density must be in [0, 1], got {args.density}")
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from gridplan.viz import plot_result_3d

    layers, rows, cols = args.shape
    start, goal = (0, 0, 0), (layers - 1, rows - 1, cols - 1)
    grid = random_voxel_grid(args.shape, args.density, args.seed, keep_free=[start, goal])
    connectivity = Connectivity(args.conn)
    result = plan(args.algo, grid, start, goal, connectivity=connectivity)
    reference = dijkstra(grid, start, goal, connectivity=connectivity)
    print(f"grid           {layers}x{rows}x{cols} voxels, density {args.density}, seed {args.seed}")
    print(f"algorithm      {args.algo}  (connectivity {args.conn})")
    print(f"status         {result.status.value}")
    print(f"path cost      {result.cost:.3f}  ({len(result.path)} voxels)")
    print(f"nodes expanded {result.nodes_expanded}  (Dijkstra: {reference.nodes_expanded})")
    print(f"runtime        {result.runtime_s * 1e3:.2f} ms")

    ax = plot_result_3d(grid, result, start, goal)
    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        ax.figure.savefig(args.save, dpi=120, bbox_inches="tight")
        print(f"saved          {args.save}")
    if not args.no_show:
        plt.show()
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
