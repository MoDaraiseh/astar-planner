# CLAUDE.md — gridplan

Never add Co-Authored-By trailers, 'Generated with Claude Code' lines, or session links to commits, PR descriptions or tags.

Path-planning library for occupancy grids (robotics): A* and baselines, Theta*, D* Lite,
inflation and costs, smoothing, 3D, ROS 2 adapter and a Nav2 plugin. Owner is a
Robotics & AI student: favour clarity and explain design decisions over cleverness.

## Rules that always apply

- No invented numbers: benchmark figures, node counts and timings in README.md, docs/ and
  CHANGELOG.md come from real `scripts/benchmark.py` runs (the deterministic ones are re-checked
  by `tests/test_benchmark_numbers.py`).
- ROS 2 and Nav2 changes count as verified only when the CI jobs pass; say so rather than
  claiming a local check.
- Commit in small, focused steps, authored as the repository owner. Push, tag or release only
  when asked.

## Commands (run from repo root; Windows paths)

```powershell
python -m venv .venv                                         # once
.venv\Scripts\python -m pip install -e ".[dev]"              # once / after dep changes
.venv\Scripts\python -m pytest -m "not slow"                 # quick tests (~45 s)
.venv\Scripts\python -m pytest                               # all tests (~2 min, incl. script tests)
.venv\Scripts\python -m pytest tests/test_search.py -q       # one file
.venv\Scripts\python -m ruff check . ; .venv\Scripts\python -m ruff format --check .
.venv\Scripts\python -m mypy                                 # types (src/, config in pyproject)
.venv\Scripts\python scripts/demo.py --map maps/maze.txt     # plot a plan (--help for options)
.venv\Scripts\python scripts/replan_demo.py --map maps/trap.txt  # D* Lite vs A* replanning
.venv\Scripts\python scripts/demo3d.py                       # 3D voxel planning
.venv\Scripts\python scripts/benchmark.py                    # comparison tables
.venv\Scripts\python scripts/generate_maps.py                # regenerate maps/
```

## Skills (`.claude/skills/`)

- `verify`: the full local validation; run it before every commit.
- `refresh-benchmarks`: re-run the benchmark and update every quoted number.
- `refresh-doc-images`: regenerate `docs/images/` with the exact commands.
- `add-planner`: checklist for adding a planning algorithm.
- `ros-nav2-change`: how to change and verify ROS/Nav2 code (CI-only verification).
- `sample-maps`: change or add a map in `maps/` and everything that loads it.
- `release`: bump the version, date the CHANGELOG and tag a release.

## Layout

- `src/gridplan/grid.py`: `OccupancyGrid`, `Connectivity` (2D and 3D values), the generic
  `SearchSpace[CellT]` protocol, `resolve_connectivity`; `free_neighbors()` is the single source
  of the 2D move rule, also used on D* Lite's mutable map.
- `src/gridplan/heuristics.py`: dimension-agnostic heuristics, `HEURISTICS`, `ADMISSIBLE` table.
- `src/gridplan/search.py`: `best_first_search` engine (generic over the cell type), `astar`,
  `dijkstra`, `greedy_best_first`, the `plan()` dispatcher, `SearchResult[CellT]`.
- `src/gridplan/maps.py`: ASCII and PNG I/O, `random_grid`, `random_maze`, `corner_endpoints`.
- `src/gridplan/inflation.py`: `inflate(grid, robot_radius_m)` (obstacles are squares, blocked
  if a disk of that radius would overlap one; touching allowed), `obstacle_distance`,
  `proximity_costs`. numpy only, no scipy.
- Costs: `OccupancyGrid.with_costs(costs in [0,1], weight)`; entering a cell costs
  `length * (1 + weight * cost)`, applied in `OccupancyGrid.neighbors` so the engine is unchanged.
  `result.cost` is then the weighted cost; use `path_cost(path)` for geometric length.
- `src/gridplan/smoothing.py`: `smooth_path` (greedy line-of-sight shortcutting, cost-aware),
  `line_of_sight`, `supercover_cells` (exact integer traversal; corner crossings check both side
  cells), `segment_cost` / `weighted_path_cost`. Smooth against the grid that was searched.
- `src/gridplan/theta_star.py`: `theta_star` (any-angle; default heuristic Euclidean, because
  Octile is inadmissible for any-angle paths). Cost-aware via `segment_cost`.
- `src/gridplan/dstar_lite.py`: `DStarLite` (optimized, lazy-deletion heap, rounded keys, own
  mutable map; cost-aware with costs charged to the cell entered) and `navigate()`
  (sensor-range exploration with D* Lite or A*; senses obstacles appearing and disappearing).
- `src/gridplan/grid3d.py`: `VoxelGrid` (cells `(layer, row, col)`, SIX/EIGHTEEN/TWENTY_SIX,
  generalized no-corner-cutting), `random_voxel_grid`, `voxel_free_neighbors`. Every planner,
  inflation, line of sight and smoothing are dimension-generic; only `navigate()` is 2D-only.
- `src/gridplan/ros.py`: ROS conversions (data row-major, y up: row = y, col = x; origin = outer
  corner of cell (0,0)). Message types imported lazily, never at module import.
- `src/gridplan/ros_node.py`: `PlannerCore` and `settings_from_parameters` (all logic, no rclpy,
  unit-tested) + a thin rclpy node; console script `gridplan-ros-planner`.
- `ros2/gridplan_msgs/`: the `PlanOnMap` service (map + start + goal -> path).
- `ros2/gridplan_nav2_plugin/`: C++ Nav2 GlobalPlanner plugin (ament_cmake, `-Werror`) that
  sends Nav2's current costmap with each request to the node's `PlanOnMap` service. Builds for
  Humble and Jazzy (`GRIDPLAN_NAV2_CANCEL_CHECKER` from CMake, exception header via
  `__has_include`). Tests: `test/nav2_end_to_end.py` (planner_server) and
  `test/nav2_sim_navigation.py` (full Nav2 on the Jazzy loopback simulator).
- `src/gridplan/viz.py`: `plot_result`, `animate_search`, `plot_navigation`, `plot_result_3d`,
  `trace_frames`, `COLORS`.
- `tests/conftest.py`: `reference_costs`, an independent Dijkstra used as ground truth. Do not
  replace it with `gridplan.search`.
- `docs/`: `GUIDE.md` (usage), `DESIGN.md`, `ROS2.md`, `BENCHMARKS.md`, `images/`.
  `tests/test_docs.py` runs every Python block in README.md and docs/*.md.

## Conventions

- `src/` layout; installs as `astar-planner` (PyPI name), imports as `gridplan`. Python >=3.10
  (ROS 2 Humble), runtime deps numpy + matplotlib only. Releases: bump the version in
  pyproject.toml, update CHANGELOG.md, push a `vX.Y.Z` tag (`.github/workflows/release.yml`).
  The version lives in pyproject.toml only (`__version__` reads package metadata).
- Coordinates are `(row, col)` tuples (`Cell`), or `(layer, row, col)` in 3D, matching numpy
  indexing. Never `(x, y)`; world x/y only appear in the ROS adapter. When plotting, x = col.
- `OccupancyGrid.occupied` is a read-only bool array, `True` = obstacle.
- Type hints everywhere and mypy clean; Google-style docstrings (ruff `D` rules in `src/`).
- Small, focused functions. New planners return `SearchResult` and match the `Planner`
  protocol (see the `add-planner` skill).
- Planners return a status for a start/goal inside an obstacle; out of bounds raises `ValueError`.
  Unsupported inputs (3D, cost-aware) raise a clear `ValueError`, never fail obscurely.
- Randomness always takes an explicit `seed` (`np.random.default_rng(seed)`).
- `viz.py` imports `pyplot` lazily; tests use the Agg backend. Colors in `COLORS` were
  CVD-validated. Re-validate if changed, and never rely on color alone (legend + marker shape).
- Tests: pytest only (no hypothesis); property tests parametrize over seeds; no skips as a way
  to dodge bad random inputs. Subprocess/script tests carry `@pytest.mark.slow`.
- Docs: Python examples must run; a `print(...)  # expected` comment must match real output.
  Mark an example that cannot run with `<!-- not-run: reason -->` right before it.
- ROS 2 and Nav2 cannot run on this machine: only the CI `ros2`, `nav2` (Humble + Jazzy) and
  `nav2-sim` jobs verify them. Paths start/end at the exact requested poses.
- Commits: conventional messages (`feat:`, `fix:`, `chore:`, `docs:`, `test:`), only after the
  `verify` skill passes. Update CHANGELOG.md for notable changes.
- Generated outputs go in `out/` (git-ignored); documentation images in `docs/images/`.
