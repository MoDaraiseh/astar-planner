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
from numpy.typing import NDArray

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
        if not (math.isfinite(self.resolution) and self.resolution > 0):
            raise ValueError(f"resolution must be positive and finite, got {self.resolution}")
        array.flags.writeable = False
        object.__setattr__(self, "occupied", array)

    @classmethod
    def empty(cls, layers: int, rows: int, cols: int) -> VoxelGrid:
        """Create an obstacle-free voxel grid."""
        return cls(np.zeros((layers, rows, cols), dtype=bool))

    @classmethod
    def from_layers(cls, layers: Sequence[OccupancyGrid]) -> VoxelGrid:
        """Stack 2D grids (bottom layer first) into a voxel grid.

        The layers must share a shape and a resolution; the bottom layer's world
        origin is kept (with ``z = 0``), so the voxel grid stays in the same map
        frame as the 2D grids it was built from.

        Raises:
            ValueError: If ``layers`` is empty, or the layers differ in shape or
                resolution.
        """
        if not layers:
            raise ValueError("need at least one layer")
        shapes = {layer.shape for layer in layers}
        if len(shapes) != 1:
            raise ValueError(f"all layers must have the same shape, got {sorted(shapes)}")
        resolutions = {layer.resolution for layer in layers}
        if len(resolutions) != 1:
            raise ValueError(f"all layers must have the same resolution, got {sorted(resolutions)}")
        _, origin_y = layers[0].origin
        origin_x = layers[0].origin[0]
        return cls(
            np.stack([layer.occupied for layer in layers]),
            resolution=layers[0].resolution,
            origin=(origin_x, origin_y, 0.0),
        )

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

    def layer(self, index: int) -> OccupancyGrid:
        """One horizontal slice as a 2D grid.

        Raises:
            IndexError: If ``index`` is outside ``0 .. layers - 1`` (a negative
                index would otherwise silently return a layer from the top).
        """
        layers = self.shape[0]
        if not 0 <= index < layers:
            raise IndexError(f"layer {index} is outside the grid of shape {self.shape}")
        return OccupancyGrid(self.occupied[index], resolution=self.resolution)

    def neighbors(
        self, cell: Cell3D, connectivity: Connectivity = Connectivity.TWENTY_SIX
    ) -> Iterator[tuple[Cell3D, float]]:
        """Yield the free cells reachable in one move, with the move's cost.

        Raises:
            ValueError: If ``connectivity`` is not a 3D connectivity.
        """
        layer, row, col = cell
        for move in _moves(connectivity):
            d_layer, d_row, d_col = move.step
            target = (layer + d_layer, row + d_row, col + d_col)
            if not self.is_free(target):
                continue
            if all(self.is_free((layer + a, row + b, col + c)) for a, b, c in move.partials):
                yield target, move.cost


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
        try:
            layer, row, col = cell
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"keep_free entries must be (layer, row, col) cells, got {cell!r}"
            ) from exc
        if not (0 <= layer < shape[0] and 0 <= row < shape[1] and 0 <= col < shape[2]):
            raise ValueError(f"keep_free cell {cell} is outside the grid of shape {shape}")
        occupied[layer, row, col] = False
    return VoxelGrid(occupied)
