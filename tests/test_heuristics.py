import math

import pytest

from conftest import first_free_cell, random_test_grid, reference_costs
from gridplan.grid import SQRT2, Connectivity, OccupancyGrid
from gridplan.heuristics import (
    ADMISSIBLE,
    HEURISTICS,
    chebyshev,
    default_heuristic,
    euclidean,
    is_admissible,
    manhattan,
    octile,
    zero,
)

A, B = (0, 0), (3, 4)  # dr = 3, dc = 4

# --- values -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("heuristic", "expected"),
    [
        (manhattan, 7.0),
        (euclidean, 5.0),
        (octile, 1.0 + 3 * SQRT2),
        (chebyshev, 4.0),
        (zero, 0.0),
    ],
)
def test_known_values(heuristic, expected):
    assert heuristic(A, B) == pytest.approx(expected)


@pytest.mark.parametrize("heuristic", HEURISTICS.values())
def test_symmetric_and_zero_at_goal(heuristic):
    assert heuristic(A, B) == pytest.approx(heuristic(B, A))
    assert heuristic(B, B) == 0.0


def test_ordering_on_a_diagonal_offset():
    # The order from loosest to tightest bound under 8-connectivity.
    assert zero(A, B) <= chebyshev(A, B) <= euclidean(A, B) <= octile(A, B)


# --- admissibility against true costs -----------------------------------------


def admissibility_cases():
    for connectivity in (Connectivity.FOUR, Connectivity.EIGHT):
        for name in sorted(ADMISSIBLE[connectivity]):
            yield pytest.param(name, connectivity, id=f"{name}-{connectivity.name}")


@pytest.mark.parametrize(("name", "connectivity"), list(admissibility_cases()))
@pytest.mark.parametrize("seed", range(10))
def test_admissible_heuristics_never_overestimate(name, connectivity, seed):
    grid = random_test_grid(seed)
    goal = first_free_cell(grid)
    true_cost = reference_costs(grid, goal, connectivity)
    h = HEURISTICS[name]
    for cell, cost in true_cost.items():
        assert h(cell, goal) <= cost + 1e-9, f"{name} overestimates at {cell}"


@pytest.mark.parametrize(("name", "connectivity"), list(admissibility_cases()))
def test_admissible_heuristics_are_consistent(name, connectivity):
    # Consistency: h(a) <= step(a, b) + h(b) for every edge. Checked on an empty
    # grid, which contains every kind of move.
    grid = OccupancyGrid.empty(7, 7)
    goal = (3, 5)
    h = HEURISTICS[name]
    rows, cols = grid.shape
    for r in range(rows):
        for c in range(cols):
            for neighbor, step in grid.neighbors((r, c), connectivity):
                assert h((r, c), goal) <= step + h(neighbor, goal) + 1e-9


def test_manhattan_overestimates_with_diagonals():
    grid = OccupancyGrid.empty(5, 5)
    true_cost = reference_costs(grid, (0, 0), Connectivity.EIGHT)
    assert true_cost[(1, 1)] == pytest.approx(SQRT2)
    assert manhattan((1, 1), (0, 0)) == 2.0 > true_cost[(1, 1)]


@pytest.mark.parametrize(
    ("connectivity", "exact"), [(Connectivity.FOUR, manhattan), (Connectivity.EIGHT, octile)]
)
def test_tightest_heuristic_is_exact_on_empty_grid(connectivity, exact):
    grid = OccupancyGrid.empty(6, 6)
    true_cost = reference_costs(grid, (0, 0), connectivity)
    for cell, cost in true_cost.items():
        assert math.isclose(exact(cell, (0, 0)), cost)


# --- registry helpers ---------------------------------------------------------


def test_is_admissible_table():
    assert is_admissible("manhattan", Connectivity.FOUR)
    assert not is_admissible("manhattan", Connectivity.EIGHT)
    assert is_admissible("octile", Connectivity.EIGHT)
    with pytest.raises(KeyError):
        is_admissible("nope", Connectivity.FOUR)


def test_default_heuristic():
    assert default_heuristic(Connectivity.FOUR) is manhattan
    assert default_heuristic(Connectivity.EIGHT) is octile
