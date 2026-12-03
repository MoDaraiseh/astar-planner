"""2D occupancy grid and neighbor generation.

Cells are ``(row, col)`` tuples that index straight into the numpy array, so
``grid.occupied[cell]`` works as-is. World coordinates (metres) come later via
``resolution`` and ``origin``, mirroring ``nav_msgs/OccupancyGrid`` in ROS 2.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import ArrayLike, NDArray

Cell = tuple[int, int]
"""A grid cell as ``(row, col)``."""

SQRT2 = math.sqrt(2.0)
"""Cost of one diagonal step on a unit grid."""

_ORTHOGONAL_STEPS: tuple[Cell, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
_DIAGONAL_STEPS: tuple[Cell, ...] = ((-1, -1), (-1, 1), (1, -1), (1, 1))


class Connectivity(Enum):
    """Which moves are allowed from a cell.

    ``FOUR``: up/down/left/right, each costing 1.
    ``EIGHT``: additionally the four diagonals, each costing sqrt(2).
    """

    FOUR = 4
    EIGHT = 8


@dataclass(frozen=True, eq=False)
class OccupancyGrid:
    """An immutable 2D occupancy grid.

    Attributes:
        occupied: Boolean array of shape ``(rows, cols)``; ``True`` marks an obstacle.
            Stored as a read-only copy, so the grid cannot change under a planner.
        resolution: Edge length of one cell in metres (unused by the planners yet).
        origin: World ``(x, y)`` of cell ``(0, 0)`` in metres (unused yet).
    """

    occupied: NDArray[np.bool_]
    resolution: float = 1.0
    origin: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        array = np.array(self.occupied, dtype=bool)  # always copies
        if array.ndim != 2:
            raise ValueError(f"occupied must be 2D, got shape {array.shape}")
        if self.resolution <= 0:
            raise ValueError(f"resolution must be positive, got {self.resolution}")
        array.flags.writeable = False
        object.__setattr__(self, "occupied", array)

    @classmethod
    def empty(cls, rows: int, cols: int) -> OccupancyGrid:
        """Create an obstacle-free grid."""
        return cls(np.zeros((rows, cols), dtype=bool))

    @classmethod
    def from_array(cls, occupied: ArrayLike) -> OccupancyGrid:
        """Create a grid from anything numpy can turn into a 2D boolean array."""
        return cls(np.asarray(occupied, dtype=bool))

    @property
    def shape(self) -> tuple[int, int]:
        """Grid size as ``(rows, cols)``."""
        rows, cols = self.occupied.shape
        return rows, cols

    def in_bounds(self, cell: Cell) -> bool:
        """Return whether ``cell`` lies inside the grid."""
        row, col = cell
        rows, cols = self.shape
        return 0 <= row < rows and 0 <= col < cols

    def is_free(self, cell: Cell) -> bool:
        """Return whether ``cell`` is inside the grid and not an obstacle."""
        return self.in_bounds(cell) and not self.occupied[cell]

    def neighbors(
        self, cell: Cell, connectivity: Connectivity = Connectivity.EIGHT
    ) -> Iterator[tuple[Cell, float]]:
        """Yield the free cells reachable in one move, with the move's cost.

        Diagonal moves never cut corners: moving diagonally requires both
        orthogonal cells beside the move to be free, so a robot of real width
        cannot squeeze between two obstacles touching only at a corner.

        Args:
            cell: The cell to expand.
            connectivity: Which move set to use.

        Yields:
            ``(neighbor, step_cost)`` pairs in a fixed, deterministic order.
        """
        return free_neighbors(self.occupied, cell, connectivity)


def free_neighbors(
    occupied: NDArray[np.bool_], cell: Cell, connectivity: Connectivity = Connectivity.EIGHT
) -> Iterator[tuple[Cell, float]]:
    """The neighbor rule on a raw boolean array (see :meth:`OccupancyGrid.neighbors`).

    Exists so planners that keep their own *mutable* map, like D* Lite, use
    exactly the same moves and corner-cutting rule as everything else.
    """
    rows, cols = occupied.shape

    def is_free(r: int, c: int) -> bool:
        return 0 <= r < rows and 0 <= c < cols and not occupied[r, c]

    row, col = cell
    for d_row, d_col in _ORTHOGONAL_STEPS:
        if is_free(row + d_row, col + d_col):
            yield (row + d_row, col + d_col), 1.0

    if connectivity is Connectivity.EIGHT:
        for d_row, d_col in _DIAGONAL_STEPS:
            if (
                is_free(row + d_row, col + d_col)
                and is_free(row + d_row, col)  # no corner-cutting: both flanking
                and is_free(row, col + d_col)  # orthogonal cells must be free
            ):
                yield (row + d_row, col + d_col), SQRT2


def adjacent_cells(
    shape: tuple[int, int], cell: Cell, connectivity: Connectivity = Connectivity.EIGHT
) -> Iterator[Cell]:
    """In-bounds cells one move away from ``cell``, ignoring obstacles."""
    rows, cols = shape
    steps = _ORTHOGONAL_STEPS + (_DIAGONAL_STEPS if connectivity is Connectivity.EIGHT else ())
    for d_row, d_col in steps:
        r, c = cell[0] + d_row, cell[1] + d_col
        if 0 <= r < rows and 0 <= c < cols:
            yield r, c
