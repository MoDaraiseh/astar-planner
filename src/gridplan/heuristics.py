"""Distance heuristics for grid search.

A heuristic ``h(cell, goal)`` estimates the remaining cost to the goal. A* returns
an optimal path if ``h`` is **admissible**, meaning it never overestimates the
true remaining cost. All heuristics here are also **consistent**
(``h(a) <= cost(a, b) + h(b)``) under the connectivities where they are admissible,
which means A* never has to reopen a closed node.

Admissibility by connectivity (orthogonal step = 1, diagonal step = sqrt(2)):

============  ===========  ===========================================
Heuristic     4-connected  8-connected
============  ===========  ===========================================
manhattan     yes (exact)  **no**: counts a diagonal step as 2 > sqrt(2)
euclidean     yes          yes
octile        yes          yes (exact on an obstacle-free grid)
chebyshev     yes          yes (weak: counts a diagonal step as 1)
zero          yes          yes (A* becomes Dijkstra)
============  ===========  ===========================================

"Exact" means it equals the true cost when there are no obstacles, which is the
tightest admissible bound and gives the fewest node expansions.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from gridplan.grid import SQRT2, Cell, Connectivity

Heuristic = Callable[[Cell, Cell], float]
"""Signature of a heuristic: ``h(cell, goal) -> estimated cost``."""


def _deltas(a: Cell, b: Cell) -> tuple[int, int]:
    """Return the absolute row and column differences between two cells."""
    return abs(a[0] - b[0]), abs(a[1] - b[1])


def manhattan(a: Cell, b: Cell) -> float:
    """L1 distance: the exact cost on an empty 4-connected grid.

    Not admissible with 8-connectivity.
    """
    d_row, d_col = _deltas(a, b)
    return float(d_row + d_col)


def euclidean(a: Cell, b: Cell) -> float:
    """Straight-line (L2) distance. Admissible for both connectivities, but loose."""
    d_row, d_col = _deltas(a, b)
    return math.hypot(d_row, d_col)


def octile(a: Cell, b: Cell) -> float:
    """Diagonal moves first, then straight ones: the exact cost on an empty 8-connected grid.

    ``min(dr, dc)`` diagonal steps cost sqrt(2) each, and the remaining
    ``|dr - dc|`` straight steps cost 1 each.
    """
    d_row, d_col = _deltas(a, b)
    return (max(d_row, d_col) - min(d_row, d_col)) + SQRT2 * min(d_row, d_col)


def chebyshev(a: Cell, b: Cell) -> float:
    """L-infinity distance: the exact cost when diagonals cost 1 (not our case).

    Admissible here, but it underestimates diagonal moves, so it expands more
    nodes than octile does.
    """
    d_row, d_col = _deltas(a, b)
    return float(max(d_row, d_col))


def zero(a: Cell, b: Cell) -> float:
    """Always 0. Turns A* into Dijkstra's algorithm."""
    return 0.0


HEURISTICS: dict[str, Heuristic] = {
    "manhattan": manhattan,
    "euclidean": euclidean,
    "octile": octile,
    "chebyshev": chebyshev,
    "zero": zero,
}
"""Name -> heuristic, used by the CLI and the benchmark."""

ADMISSIBLE: dict[Connectivity, frozenset[str]] = {
    Connectivity.FOUR: frozenset(HEURISTICS),
    Connectivity.EIGHT: frozenset(HEURISTICS) - {"manhattan"},
}
"""Names of the heuristics that are admissible under each connectivity."""


def is_admissible(name: str, connectivity: Connectivity) -> bool:
    """Return whether the named heuristic is admissible under ``connectivity``."""
    if name not in HEURISTICS:
        raise KeyError(f"unknown heuristic {name!r}; choose from {sorted(HEURISTICS)}")
    return name in ADMISSIBLE[connectivity]


def default_heuristic(connectivity: Connectivity) -> Heuristic:
    """Return the tightest admissible heuristic for ``connectivity``."""
    return manhattan if connectivity is Connectivity.FOUR else octile
