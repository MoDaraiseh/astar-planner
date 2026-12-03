"""Creating occupancy grids: ASCII files, PNG images and seeded random generators.

ASCII format (one character per cell, one line per row)::

    S...#....
    .##.#.##.
    ....#...G

``#`` is an obstacle, ``.`` is free, ``S`` and ``G`` are free cells marking the
optional start and goal.

PNG format: dark pixels are obstacles, light pixels are free. Transparent
pixels count as free (they are composited over white).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
from numpy.typing import NDArray

from gridplan.grid import Cell, OccupancyGrid

OBSTACLE, FREE, START, GOAL = "#", ".", "S", "G"
_LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114])  # ITU-R BT.601 RGB -> gray


@dataclass(frozen=True)
class GridMap:
    """A grid plus the optional start and goal stored alongside it."""

    grid: OccupancyGrid
    start: Cell | None = None
    goal: Cell | None = None


# --- ASCII ------------------------------------------------------------------


def parse_ascii(text: str) -> GridMap:
    """Parse an ASCII map (see module docstring).

    Blank lines at the start and end are ignored.

    Raises:
        ValueError: On an empty map, rows of different lengths, an unknown
            character, or more than one ``S`` or ``G``.
    """
    lines = text.strip("\r\n").splitlines()  # CRLF text from a pipe or HTTP: drop both chars
    if not lines or not lines[0]:
        raise ValueError("map is empty")
    width = len(lines[0])

    occupied = np.zeros((len(lines), width), dtype=bool)
    markers: dict[str, Cell] = {}
    for row, line in enumerate(lines):
        if len(line) != width:
            raise ValueError(f"row {row} has length {len(line)}, expected {width}")
        for col, char in enumerate(line):
            _parse_cell(char, (row, col), occupied, markers)

    return GridMap(OccupancyGrid(occupied), markers.get(START), markers.get(GOAL))


def _parse_cell(char: str, cell: Cell, occupied: NDArray[np.bool_], markers: dict[str, Cell]):
    """Record one map character into ``occupied`` / ``markers``."""
    if char == OBSTACLE:
        occupied[cell] = True
    elif char in (START, GOAL):
        if char in markers:
            raise ValueError(f"more than one {char!r} marker (at {markers[char]} and {cell})")
        markers[char] = cell
    elif char != FREE:
        raise ValueError(f"unknown character {char!r} at (row, col) {cell}")


def to_ascii(grid_map: GridMap) -> str:
    """Render a map in the ASCII format; the inverse of :func:`parse_ascii`.

    Raises:
        ValueError: If the start or goal is outside the grid, sits on an
            obstacle, or both markers name the same cell. Writing either would
            silently erase an obstacle (or lose a marker) on the round trip.
    """
    grid = grid_map.grid
    for name, cell in (("start", grid_map.start), ("goal", grid_map.goal)):
        if cell is None:
            continue
        if not grid.in_bounds(cell):
            raise ValueError(f"{name} {cell} is outside the grid of shape {grid.shape}")
        if not grid.is_free(cell):
            raise ValueError(f"{name} {cell} is on an obstacle")
    if grid_map.start is not None and grid_map.start == grid_map.goal:
        raise ValueError(f"start and goal are the same cell {grid_map.start}")
    chars = np.where(grid.occupied, OBSTACLE, FREE)
    if grid_map.start is not None:
        chars[grid_map.start] = START
    if grid_map.goal is not None:
        chars[grid_map.goal] = GOAL
    return "\n".join("".join(row) for row in chars) + "\n"


def load_ascii(path: str | Path) -> GridMap:
    """Load an ASCII map file (UTF-8, with or without a BOM)."""
    return parse_ascii(Path(path).read_text(encoding="utf-8-sig"))


def save_ascii(grid_map: GridMap, path: str | Path) -> None:
    """Write a map to an ASCII file."""
    Path(path).write_text(to_ascii(grid_map), encoding="utf-8")


# --- PNG --------------------------------------------------------------------


def load_png(path: str | Path, threshold: float = 0.5, resolution: float = 1.0) -> OccupancyGrid:
    """Load a PNG as a grid: pixels darker than ``threshold`` are obstacles.

    Args:
        path: Image file. One pixel becomes one cell; image row 0 is grid row 0.
        threshold: Gray level in [0, 1] below which a pixel is an obstacle.
        resolution: Metres per cell, stored on the grid.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    gray = image_to_gray(mpimg.imread(Path(path)))
    return OccupancyGrid(gray < threshold, resolution=resolution)


def image_to_gray(image: NDArray) -> NDArray[np.floating]:
    """Convert a gray, RGB or RGBA image array to gray levels in [0, 1].

    Integer images are scaled by their dtype's maximum, so 16-bit images are
    normalised by 65535 rather than 255 (which used to return levels far above
    1 and turn near-black pixels into "free").
    """
    source = np.asarray(image)
    pixels = np.asarray(source, dtype=float)
    if np.issubdtype(source.dtype, np.integer):
        pixels = pixels / np.iinfo(source.dtype).max
    if pixels.ndim == 2:
        levels: NDArray[np.floating] = np.clip(pixels, 0.0, 1.0)
        return levels
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
        raise ValueError(f"unsupported image shape {pixels.shape}")
    gray = pixels[..., :3] @ _LUMA_WEIGHTS
    if pixels.shape[2] == 4:  # composite over white: transparent = free
        alpha = pixels[..., 3]
        gray = gray * alpha + (1.0 - alpha)
    levels = np.clip(gray, 0.0, 1.0)  # the luma weights sum to 0.9999999999999999
    return levels


def save_png(grid: OccupancyGrid, path: str | Path) -> None:
    """Save a grid as a black (obstacle) and white (free) PNG, one pixel per cell."""
    mpimg.imsave(Path(path), ~grid.occupied, cmap="gray", vmin=0, vmax=1)


# --- random generators ------------------------------------------------------


def corner_endpoints(grid: OccupancyGrid) -> tuple[Cell, Cell]:
    """Default start and goal: the first and last free cells in row-major order.

    On most maps these are near the top-left and bottom-right corners.

    Raises:
        ValueError: If the grid has no free cell.
    """
    rows, cols = np.nonzero(~grid.occupied)
    if rows.size == 0:
        raise ValueError("grid has no free cells")
    return (int(rows[0]), int(cols[0])), (int(rows[-1]), int(cols[-1]))


def random_grid(
    shape: tuple[int, int],
    density: float,
    seed: int,
    keep_free: Iterable[Cell] = (),
) -> OccupancyGrid:
    """Generate a grid where each cell is an obstacle with probability ``density``.

    Args:
        shape: ``(rows, cols)``.
        density: Obstacle probability in [0, 1].
        seed: Random seed; the same seed always gives the same grid.
        keep_free: Cells forced to be free, e.g. the start and goal.
    """
    if not 0.0 <= density <= 1.0:
        raise ValueError(f"density must be in [0, 1], got {density}")
    rng = np.random.default_rng(seed)
    occupied = rng.random(shape) < density
    for cell in keep_free:
        try:
            row, col = cell
        except (TypeError, ValueError) as exc:
            raise ValueError(f"keep_free entries must be (row, col) cells, got {cell!r}") from exc
        if not (0 <= row < shape[0] and 0 <= col < shape[1]):
            raise ValueError(f"keep_free cell {cell} is outside the grid of shape {shape}")
        occupied[row, col] = False
    return OccupancyGrid(occupied)


def random_maze(rows: int, cols: int, seed: int) -> OccupancyGrid:
    """Generate a perfect maze (exactly one route between any two free cells).

    Uses an iterative depth-first "recursive backtracker". Rooms sit on odd
    coordinates, walls on even ones, so ``rows`` and ``cols`` must be odd and >= 3.
    The free cells are ``(1, 1)`` ... ``(rows - 2, cols - 2)``.
    """
    if rows < 3 or cols < 3 or rows % 2 == 0 or cols % 2 == 0:
        raise ValueError(f"maze size must be odd and >= 3, got {rows}x{cols}")
    rng = np.random.default_rng(seed)
    occupied = np.ones((rows, cols), dtype=bool)
    start = (1, 1)
    occupied[start] = False
    stack = [start]
    while stack:
        row, col = stack[-1]
        unvisited = [
            (row + d_row, col + d_col)
            for d_row, d_col in ((-2, 0), (2, 0), (0, -2), (0, 2))
            if 0 < row + d_row < rows
            and 0 < col + d_col < cols
            and occupied[row + d_row, col + d_col]
        ]
        if not unvisited:
            stack.pop()
            continue
        nxt = unvisited[rng.integers(len(unvisited))]
        occupied[(row + nxt[0]) // 2, (col + nxt[1]) // 2] = False  # knock down the wall
        occupied[nxt] = False
        stack.append(nxt)
    return OccupancyGrid(occupied)
