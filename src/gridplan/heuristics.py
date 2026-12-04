"""Distance heuristics for grid search, in 2D or 3D.

A heuristic ``h(cell, goal)`` estimates the remaining cost to the goal. A* returns
an optimal path if ``h`` is **admissible**, meaning it never overestimates the
true remaining cost. All heuristics here are also **consistent**
(``h(a) <= cost(a, b) + h(b)``) under the connectivities where they are admissible,
which means A* never has to reopen a closed node.

Admissibility by connectivity (a move along k axes costs sqrt(k)):

=========  =====  =====  =====  ======  ======
Heuristic  4      8      6      18      26
=========  =====  =====  =====  ======  ======
manhattan  exact  no     exact  no      no
euclidean  yes    yes    yes    yes     yes
octile     yes    exact  yes    yes     exact
chebyshev  yes    yes    yes    yes     yes
zero       yes    yes    yes    yes     yes
=========  =====  =====  =====  ======  ======

"Exact" means it equals the true cost when there are no obstacles, which is the
tightest admissible bound and gives the fewest node expansions. Manhattan fails
whenever diagonal moves exist: it counts a k-axis move as k > sqrt(k). Octile is
the exact cost on an empty grid where *all* diagonals are allowed (8 or 26), so on
any subset of those moves (4, 6, 18) it can only underestimate: still admissible.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from gridplan.grid import SQRT2, Connectivity, Node

SQRT3 = math.sqrt(3.0)

Heuristic = Callable[[Node, Node], float]
"""Signature of a heuristic: ``h(cell, goal) -> estimated cost``, for 2D or 3D cells."""


def _deltas(a: Node, b: Node) -> list[int]:
    """Absolute per-axis differences between two cells of the same dimension.

    The heuristics below compute 2D cells directly instead (they run once per
    expansion or more, so the list here is measurable overhead); the 2D branches
    give exactly the same values.
    """
    return [abs(x - y) for x, y in zip(a, b, strict=True)]


def manhattan(a: Node, b: Node) -> float:
    """L1 distance: the exact cost on an empty 4- or 6-connected grid.

    Not admissible when diagonal moves are allowed.
    """
    if len(a) == 2:
        return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))
    return float(sum(_deltas(a, b)))


def euclidean(a: Node, b: Node) -> float:
    """Straight-line (L2) distance. Admissible for every connectivity, but loose."""
    if len(a) == 2:
        return math.hypot(abs(a[0] - b[0]), abs(a[1] - b[1]))
    return math.hypot(*_deltas(a, b))


def octile(a: Node, b: Node) -> float:
    """Most-diagonal-first distance: exact on an empty 8- (2D) or 26-connected (3D) grid.

    2D: ``min(dr, dc)`` diagonal steps of sqrt(2), then ``|dr - dc|`` straight steps.
    3D, with the offsets sorted ``d1 >= d2 >= d3``: ``d3`` corner diagonals
    (sqrt(3)), ``d2 - d3`` edge diagonals (sqrt(2)), then ``d1 - d2`` straight
    steps.
    """
    if len(a) == 2:  # kept exactly as the original 2D formula
        d_row, d_col = abs(a[0] - b[0]), abs(a[1] - b[1])
        return (max(d_row, d_col) - min(d_row, d_col)) + SQRT2 * min(d_row, d_col)
    d1, d2, d3 = sorted(_deltas(a, b), reverse=True)
    return (d1 - d2) + SQRT2 * (d2 - d3) + SQRT3 * d3


def chebyshev(a: Node, b: Node) -> float:
    """L-infinity distance: the exact cost if every move cost 1 (not our case).

    Admissible everywhere, but it underestimates diagonal moves, so it expands
    more nodes than octile does.
    """
    if len(a) == 2:
        return float(max(abs(a[0] - b[0]), abs(a[1] - b[1])))
    return float(max(_deltas(a, b)))


def zero(a: Node, b: Node) -> float:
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
    Connectivity.SIX: frozenset(HEURISTICS),
    Connectivity.EIGHTEEN: frozenset(HEURISTICS) - {"manhattan"},
    Connectivity.TWENTY_SIX: frozenset(HEURISTICS) - {"manhattan"},
}
"""Names of the heuristics that are admissible under each connectivity."""


def is_admissible(name: str, connectivity: Connectivity) -> bool:
    """Return whether the named heuristic is admissible under ``connectivity``."""
    if name not in HEURISTICS:
        raise KeyError(f"unknown heuristic {name!r}; choose from {sorted(HEURISTICS)}")
    return name in ADMISSIBLE[connectivity]


def default_heuristic(connectivity: Connectivity) -> Heuristic:
    """Return the tightest admissible heuristic for ``connectivity``.

    Manhattan without diagonals (4, 6), octile with them (8, 18, 26). For 18 the
    exact empty-grid distance has no simple closed form; octile is admissible
    and close.
    """
    if connectivity in (Connectivity.FOUR, Connectivity.SIX):
        return manhattan
    return octile
