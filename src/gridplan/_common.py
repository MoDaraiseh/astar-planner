"""Small helpers shared by the planners (search, Theta*, D* Lite).

Internal to the package: import them from here, not from ``gridplan``.
"""

from __future__ import annotations

import time
from typing import Any

HEAP_KEY_DECIMALS = 9
"""Precision of priority keys; far finer than any real step cost, coarser than float noise."""


def heap_key(value: float) -> float:
    """Round a priority so that mathematically equal values compare equal.

    With sqrt(2) step costs, sums computed in different orders differ in the last
    bit; rounding lets tie-breaking (and D* Lite's key comparisons) work as intended.
    """
    return round(value, HEAP_KEY_DECIMALS)


def check_in_bounds(grid: Any, cell: Any, name: str) -> None:
    """Raise ``ValueError`` if ``cell`` is outside ``grid``."""
    if not grid.in_bounds(cell):
        raise ValueError(f"{name} {cell} is outside the grid of shape {grid.shape}")


def elapsed(t_start: float) -> float:
    """Seconds since ``t_start`` (a ``time.perf_counter()`` value)."""
    return time.perf_counter() - t_start
