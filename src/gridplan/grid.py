"""2D occupancy grid, neighbor generation, and the interface every grid shares.

Cells are ``(row, col)`` tuples that index straight into the numpy array, so
``grid.occupied[cell]`` works as-is. World coordinates (metres) come later via
``resolution`` and ``origin``, mirroring ``nav_msgs/OccupancyGrid`` in ROS 2.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

Cell = tuple[int, int]
"""A 2D grid cell as ``(row, col)``."""

Node = tuple[int, ...]
"""A cell of any dimension."""

CellT = TypeVar("CellT", bound=tuple[int, ...])
"""The cell type of a particular grid: ``Cell`` for 2D, ``Cell3D`` for 3D. The search
engine is generic over it, so planning on a 2D grid gives a 2D path, and so on."""

SQRT2 = math.sqrt(2.0)
"""Cost of one diagonal step on a unit grid."""

_ORTHOGONAL_STEPS: tuple[Cell, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
_DIAGONAL_STEPS: tuple[Cell, ...] = ((-1, -1), (-1, 1), (1, -1), (1, 1))


class Connectivity(Enum):
    """Which moves are allowed from a cell. A move along k axes costs sqrt(k).

    2D grids:

    * ``FOUR``: up/down/left/right (cost 1).
    * ``EIGHT``: plus the four diagonals (cost sqrt(2)).

    3D grids (see :class:`gridplan.grid3d.VoxelGrid`):

    * ``SIX``: the six face neighbours (cost 1).
    * ``EIGHTEEN``: plus the twelve edge diagonals (cost sqrt(2)).
    * ``TWENTY_SIX``: plus the eight corner diagonals (cost sqrt(3)).
    """

    FOUR = 4
    EIGHT = 8
    SIX = 6
    EIGHTEEN = 18
    TWENTY_SIX = 26

    @property
    def dims(self) -> int:
        """Number of grid dimensions this connectivity is for (2 or 3)."""
        return 2 if self in (Connectivity.FOUR, Connectivity.EIGHT) else 3

    @property
    def max_axes(self) -> int:
        """The most axes a single move may change at once."""
        return {4: 1, 8: 2, 6: 1, 18: 2, 26: 3}[self.value]


class SearchSpace(Protocol[CellT]):
    """What the search engine needs from a grid.

    :class:`OccupancyGrid` and :class:`gridplan.grid3d.VoxelGrid` both provide it.
    """

    @property
    def shape(self) -> tuple[int, ...]:
        """Grid size along each axis."""
        ...

    def in_bounds(self, cell: CellT) -> bool:
        """Whether ``cell`` lies inside the grid."""
        ...

    def is_free(self, cell: CellT) -> bool:
        """Whether ``cell`` is inside the grid and not an obstacle."""
        ...

    def neighbors(self, cell: CellT, connectivity: Connectivity) -> Iterator[tuple[CellT, float]]:
        """Free cells one legal move away, with the move's cost."""
        ...


def check_connectivity(connectivity: Connectivity, dims: int) -> None:
    """Raise ``ValueError`` if ``connectivity`` is not meant for a ``dims``-D grid."""
    if connectivity.dims != dims:
        valid = [c.name for c in Connectivity if c.dims == dims]
        raise ValueError(
            f"{connectivity.name} is for {connectivity.dims}D grids; use one of {valid}"
        )


def resolve_connectivity(grid: SearchSpace[Any], connectivity: Connectivity | None) -> Connectivity:
    """Validate ``connectivity`` for ``grid``, or pick the default: EIGHT (2D) / TWENTY_SIX (3D)."""
    dims = len(grid.shape)
    if connectivity is None:
        return Connectivity.EIGHT if dims == 2 else Connectivity.TWENTY_SIX
    check_connectivity(connectivity, dims)
    return connectivity


@dataclass(frozen=True, eq=False)
class OccupancyGrid:
    """An immutable 2D occupancy grid.

    Attributes:
        occupied: Boolean array of shape ``(rows, cols)``; ``True`` marks an obstacle.
            Stored as a read-only copy, so the grid cannot change under a planner.
        resolution: Edge length of one cell in metres (used by inflation and ROS).
        origin: World ``(x, y)`` in metres of the outer corner of cell ``(0, 0)``,
            as in ROS (see :mod:`gridplan.ros`). Row index runs along y, column along x.
        costs: Optional per-cell traversal cost in ``[0, 1]`` (0 = no penalty), e.g.
            closeness to obstacles. Use :meth:`with_costs` to attach it.
        cost_weight: How strongly ``costs`` count. Entering cell ``n`` costs
            ``step_length * (1 + cost_weight * costs[n])``; 0 means plain distance.

    Because every move still costs at least its length, all admissible
    heuristics stay admissible (and consistent) on a cost grid, so A* remains
    optimal; it just optimizes the weighted cost instead of pure distance.
    """

    occupied: NDArray[np.bool_]
    resolution: float = 1.0
    origin: tuple[float, float] = (0.0, 0.0)
    costs: NDArray[np.floating] | None = None
    cost_weight: float = 0.0

    def __post_init__(self) -> None:
        array = np.array(self.occupied, dtype=bool)  # always copies
        if array.ndim != 2:
            raise ValueError(f"occupied must be 2D, got shape {array.shape}")
        if self.resolution <= 0:
            raise ValueError(f"resolution must be positive, got {self.resolution}")
        array.flags.writeable = False
        object.__setattr__(self, "occupied", array)
        if self.cost_weight < 0 or not math.isfinite(self.cost_weight):
            raise ValueError(f"cost_weight must be finite and >= 0, got {self.cost_weight}")
        if self.costs is not None:
            costs = np.array(self.costs, dtype=float)
            if costs.shape != array.shape:
                raise ValueError(f"costs shape {costs.shape} != grid shape {array.shape}")
            if not np.all(np.isfinite(costs)) or costs.min() < 0 or costs.max() > 1:
                raise ValueError("costs must be finite and within [0, 1]")
            costs.flags.writeable = False
            object.__setattr__(self, "costs", costs)
        # Fast neighbor lookup (a performance detail, not part of the API): a flat list
        # of "free" flags with a one-cell blocked border, so a move is one list index
        # and no bounds check. Python list indexing is far faster than numpy scalars.
        rows, cols = array.shape
        width = cols + 2
        free_flat = np.pad(~array, 1, constant_values=False).ravel().tolist()
        object.__setattr__(self, "_free_flat", free_flat)
        object.__setattr__(self, "_flat_width", width)
        object.__setattr__(self, "_move_tables", _flat_move_tables(width))

    @property
    def is_cost_aware(self) -> bool:
        """Whether moves cost more than their length somewhere on this grid."""
        return self.costs is not None and self.cost_weight > 0

    def with_costs(self, costs: ArrayLike, weight: float = 1.0) -> OccupancyGrid:
        """Return a copy of this grid with traversal costs attached.

        Args:
            costs: Per-cell cost in ``[0, 1]``, same shape as the grid.
            weight: How strongly the costs count (see the class docstring).
        """
        return OccupancyGrid(
            self.occupied,
            self.resolution,
            self.origin,
            costs=np.asarray(costs, dtype=float),
            cost_weight=weight,
        )

    def with_occupied(self, occupied: ArrayLike) -> OccupancyGrid:
        """Return a copy with a different obstacle array but the same metadata and costs."""
        return OccupancyGrid(
            np.asarray(occupied, dtype=bool),
            self.resolution,
            self.origin,
            costs=self.costs,
            cost_weight=self.cost_weight,
        )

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
        check_connectivity(connectivity, 2)
        moves = self._fast_neighbors(cell, connectivity)
        if not self.is_cost_aware:
            return iter(moves)
        return self._weighted(iter(moves))

    def _fast_neighbors(self, cell: Cell, connectivity: Connectivity) -> list[tuple[Cell, float]]:
        """Same moves, order and corner rule as :func:`free_neighbors`, via the flat table."""
        free: list[bool] = self._free_flat  # type: ignore[attr-defined]
        row, col = cell
        base = (row + 1) * self._flat_width + col + 1  # type: ignore[attr-defined]
        found = []
        for d_row, d_col, delta, cost, side_a, side_b in self._move_tables[connectivity]:  # type: ignore[attr-defined]
            if free[base + delta] and (
                side_a == 0 or (free[base + side_a] and free[base + side_b])
            ):
                found.append(((row + d_row, col + d_col), cost))
        return found

    def _weighted(self, moves: Iterator[tuple[Cell, float]]) -> Iterator[tuple[Cell, float]]:
        assert self.costs is not None
        for neighbor, step in moves:
            yield neighbor, step * (1.0 + self.cost_weight * float(self.costs[neighbor]))


def _flat_move_tables(
    width: int,
) -> dict[Connectivity, list[tuple[int, int, int, float, int, int]]]:
    """Per connectivity: ``(d_row, d_col, flat_delta, cost, side_a, side_b)`` for each move.

    ``side_a`` and ``side_b`` are the flat offsets of the two cells beside a diagonal
    (0 for straight moves). The order matches :func:`free_neighbors` exactly.
    """
    straight = [(dr, dc, dr * width + dc, 1.0, 0, 0) for dr, dc in _ORTHOGONAL_STEPS]
    diagonal = [(dr, dc, dr * width + dc, SQRT2, dr * width, dc) for dr, dc in _DIAGONAL_STEPS]
    return {Connectivity.FOUR: straight, Connectivity.EIGHT: straight + diagonal}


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
