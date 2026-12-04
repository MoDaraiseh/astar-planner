"""3D voxel grids, e.g. for drones or for a rover planning across terrain layers.

Cells are ``(layer, row, col)`` tuples that index straight into the numpy array;
``layer`` is the vertical axis (layer 0 is the bottom). The search engine,
heuristics and A* / Dijkstra / Greedy work unchanged: they only use the
:class:`gridplan.grid.SearchSpace` interface that :class:`VoxelGrid` provides.

Moves (see :class:`gridplan.grid.Connectivity`): ``SIX`` (faces), ``EIGHTEEN``
(plus edge diagonals) or ``TWENTY_SIX`` (plus corner diagonals). A move along k
axes costs sqrt(k).

No corner-cutting, generalized: a move along several axes is allowed only if
every "partial" step is free too. A corner diagonal (1, 1, 1) needs the three
face cells (1, 0, 0), (0, 1, 0), (0, 0, 1) and the three edge cells (1, 1, 0),
(1, 0, 1), (0, 1, 1) to be free. In 2D this is exactly the existing rule that
both cells beside a diagonal must be free.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy.typing import ArrayLike, NDArray

from gridplan.grid import Connectivity, OccupancyGrid, check_connectivity

Cell3D = tuple[int, int, int]
"""A 3D cell as ``(layer, row, col)``."""


@dataclass(frozen=True)
class _Move:
    step: Cell3D
    cost: float
    partials: tuple[Cell3D, ...]  # offsets that must also be free (no corner-cutting)


@cache
def _moves(connectivity: Connectivity) -> tuple[_Move, ...]:
    """All moves for a 3D connectivity, in a fixed order (fewest axes first)."""
    check_connectivity(connectivity, 3)
    moves = []
    for d_layer, d_row, d_col in itertools.product((-1, 0, 1), repeat=3):
        step: Cell3D = (d_layer, d_row, d_col)
        axes = [i for i, d in enumerate(step) if d]
        if not axes or len(axes) > connectivity.max_axes:
            continue
        partials: list[Cell3D] = []
        for size in range(1, len(axes)):  # every proper, non-empty subset of the axes
            for subset in itertools.combinations(axes, size):
                a, b, c = (step[i] if i in subset else 0 for i in range(3))
                partials.append((a, b, c))
        moves.append(_Move(step, math.sqrt(len(axes)), tuple(partials)))
    moves.sort(key=lambda m: (len(m.partials), m.step))
    return tuple(moves)


@dataclass(frozen=True, eq=False)
class VoxelGrid:
    """An immutable 3D occupancy grid.

    Attributes:
        occupied: Boolean array of shape ``(layers, rows, cols)``; ``True`` = obstacle.
        resolution: Edge length of one voxel in metres.
        origin: World ``(x, y, z)`` of voxel ``(0, 0, 0)`` in metres.
    """

    occupied: NDArray[np.bool_]
    resolution: float = 1.0
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        array = np.array(self.occupied, dtype=bool)
        if array.ndim != 3:
            raise ValueError(f"occupied must be 3D, got shape {array.shape}")
        if self.resolution <= 0:
            raise ValueError(f"resolution must be positive, got {self.resolution}")
        array.flags.writeable = False
        object.__setattr__(self, "occupied", array)

    @classmethod
    def empty(cls, layers: int, rows: int, cols: int) -> VoxelGrid:
        """Create an obstacle-free voxel grid."""
        return cls(np.zeros((layers, rows, cols), dtype=bool))

    @classmethod
    def from_layers(cls, layers: Sequence[OccupancyGrid]) -> VoxelGrid:
        """Stack 2D grids (bottom layer first) into a voxel grid."""
        if not layers:
            raise ValueError("need at least one layer")
        shapes = {layer.shape for layer in layers}
        if len(shapes) != 1:
            raise ValueError(f"all layers must have the same shape, got {sorted(shapes)}")
        return cls(np.stack([layer.occupied for layer in layers]), resolution=layers[0].resolution)

    @property
    def shape(self) -> tuple[int, int, int]:
        """Grid size as ``(layers, rows, cols)``."""
        layers, rows, cols = self.occupied.shape
        return layers, rows, cols

    def in_bounds(self, cell: Cell3D) -> bool:
        """Return whether ``cell`` lies inside the grid."""
        return len(cell) == 3 and all(0 <= c < n for c, n in zip(cell, self.shape, strict=True))

    def is_free(self, cell: Cell3D) -> bool:
        """Return whether ``cell`` is inside the grid and not an obstacle."""
        return self.in_bounds(cell) and not self.occupied[cell]

    def with_occupied(self, occupied: ArrayLike) -> VoxelGrid:
        """Return a copy with a different obstacle array but the same metadata."""
        return VoxelGrid(np.asarray(occupied, dtype=bool), self.resolution, self.origin)

    @property
    def is_cost_aware(self) -> bool:
        """Voxel grids carry no traversal costs (see :meth:`OccupancyGrid.with_costs`)."""
        return False

    def layer(self, index: int) -> OccupancyGrid:
        """One horizontal slice as a 2D grid."""
        return OccupancyGrid(self.occupied[index], resolution=self.resolution)

    def neighbors(
        self, cell: Cell3D, connectivity: Connectivity = Connectivity.TWENTY_SIX
    ) -> Iterator[tuple[Cell3D, float]]:
        """Yield the free cells reachable in one move, with the move's cost.

        Raises:
            ValueError: If ``connectivity`` is not a 3D connectivity.
        """
        return voxel_free_neighbors(self.occupied, cell, connectivity)


def voxel_free_neighbors(
    occupied: NDArray[np.bool_], cell: Cell3D, connectivity: Connectivity
) -> Iterator[tuple[Cell3D, float]]:
    """The 3D move rule on a raw boolean array (see :meth:`VoxelGrid.neighbors`).

    Exists so planners that keep their own *mutable* map, like D* Lite, use
    exactly the same moves and corner rule as :class:`VoxelGrid`.
    """
    layers, rows, cols = occupied.shape

    def is_free(c: Cell3D) -> bool:
        return 0 <= c[0] < layers and 0 <= c[1] < rows and 0 <= c[2] < cols and not occupied[c]

    layer, row, col = cell
    for move in _moves(connectivity):
        d_layer, d_row, d_col = move.step
        target = (layer + d_layer, row + d_row, col + d_col)
        if is_free(target) and all(
            is_free((layer + a, row + b, col + c)) for a, b, c in move.partials
        ):
            yield target, move.cost


def adjacent_voxels(
    shape: tuple[int, ...], cell: Cell3D, connectivity: Connectivity
) -> Iterator[Cell3D]:
    """In-bounds voxels one move away from ``cell``, ignoring obstacles."""
    layers, rows, cols = shape
    for move in _moves(connectivity):
        c = (cell[0] + move.step[0], cell[1] + move.step[1], cell[2] + move.step[2])
        if 0 <= c[0] < layers and 0 <= c[1] < rows and 0 <= c[2] < cols:
            yield c


def random_voxel_grid(
    shape: tuple[int, int, int],
    density: float,
    seed: int,
    keep_free: Iterable[Cell3D] = (),
) -> VoxelGrid:
    """A voxel grid where each voxel is an obstacle with probability ``density``.

    Args:
        shape: ``(layers, rows, cols)``.
        density: Obstacle probability in [0, 1].
        seed: Random seed; the same seed always gives the same grid.
        keep_free: Voxels forced to be free, e.g. the start and goal.
    """
    if not 0.0 <= density <= 1.0:
        raise ValueError(f"density must be in [0, 1], got {density}")
    occupied = np.random.default_rng(seed).random(shape) < density
    for cell in keep_free:
        occupied[cell] = False
    return VoxelGrid(occupied)
