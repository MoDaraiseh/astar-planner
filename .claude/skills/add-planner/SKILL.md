---
name: add-planner
description: Checklist for adding a new planning algorithm to gridplan so it matches the existing planners' interface, tests, CLI, benchmark and docs. Use when asked to implement a new planner or search variant (e.g. JPS, bidirectional A*, ARA*, Lazy Theta*).
---

# Add a planner

Follow the existing planners (`search.py`, `theta_star.py`, `dstar_lite.py`).

## Interface

- Signature like `astar(grid, start, goal, *, heuristic=None, connectivity=None, record_trace=False) -> SearchResult[CellT]`.
- If it is a best-first variant, implement it as a priority function for
  `best_first_search` rather than a new loop.
- Validate inputs the same way: out of bounds raises `ValueError`; start or goal in
  an obstacle returns `START_INVALID` / `GOAL_INVALID`; resolve connectivity with
  `resolve_connectivity`.
- Support cost-aware grids (`grid.is_cost_aware`; see `theta_star` and `dstar_lite`) or
  raise a clear `ValueError`; same for 3D grids.
- Add it to `plan()` and `ALGORITHMS` in `search.py`, and export it in `__init__.py`.

## Tests (new file `tests/test_<name>.py`)

- The required edge cases: simple path, no path, start == goal, start/goal in an
  obstacle, out of bounds.
- A property test on seeded random maps against an independent reference
  (`reference_costs` / `assert_valid_path` in `tests/conftest.py`): exact cost if the
  planner is optimal, otherwise a stated bound.
- A mutation check: break the key line on purpose, confirm tests fail, restore.

## Everywhere else

- `scripts/demo.py --algo` (choices come from `ALGORITHMS`), the benchmark
  `configurations()`, `docs/GUIDE.md` (a section with a runnable example whose
  `print` comments state real output), `docs/DESIGN.md` if it needs new reasoning,
  the README "What's inside" table, and `CHANGELOG.md`.
- Then run the `verify` skill, and `refresh-benchmarks` if the benchmark changed.
