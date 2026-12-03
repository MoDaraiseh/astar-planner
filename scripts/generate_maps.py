"""Regenerate the sample maps in ``maps/`` (deterministic: fixed seeds).

Usage:
    python scripts/generate_maps.py
"""

from pathlib import Path

import numpy as np

from gridplan.grid import OccupancyGrid
from gridplan.maps import GridMap, random_grid, random_maze, save_ascii, save_png

MAPS_DIR = Path(__file__).resolve().parents[1] / "maps"


def open_field() -> GridMap:
    """Sparse random obstacles: where heuristics shine."""
    shape = (30, 50)
    start, goal = (1, 1), (shape[0] - 2, shape[1] - 2)
    grid = random_grid(shape, density=0.18, seed=7, keep_free=[start, goal])
    return GridMap(grid, start, goal)


def maze() -> GridMap:
    """A perfect maze: one route, lots of dead ends."""
    grid = random_maze(25, 41, seed=3)
    return GridMap(grid, (1, 1), (23, 39))


def trap() -> GridMap:
    """A U-shaped trap facing the goal.

    Greedy Best-First heads straight into the U and has to flood it before
    escaping, so it loses its usual speed advantage over A*.
    """
    occupied = np.zeros((25, 40), dtype=bool)
    occupied[4:21, 26] = True  # back wall of the U (between start and goal)
    occupied[4, 10:27] = True  # top arm
    occupied[20, 10:27] = True  # bottom arm
    return GridMap(OccupancyGrid(occupied), (12, 16), (12, 37))


def warehouse() -> OccupancyGrid:
    """Shelving aisles, saved as a PNG to exercise the image loader."""
    occupied = np.zeros((60, 90), dtype=bool)
    occupied[[0, -1], :] = True
    occupied[:, [0, -1]] = True
    for top in range(8, 52, 10):  # rows of shelves
        for left in range(8, 80, 14):  # shelf units, with gaps between them
            occupied[top : top + 4, left : left + 10] = True
    return OccupancyGrid(occupied)


def main() -> None:
    MAPS_DIR.mkdir(exist_ok=True)
    save_ascii(open_field(), MAPS_DIR / "open_field.txt")
    save_ascii(maze(), MAPS_DIR / "maze.txt")
    save_ascii(trap(), MAPS_DIR / "trap.txt")
    save_png(warehouse(), MAPS_DIR / "warehouse.png")
    for path in sorted(MAPS_DIR.iterdir()):
        print(f"wrote {path.relative_to(MAPS_DIR.parent)}")


if __name__ == "__main__":
    main()
